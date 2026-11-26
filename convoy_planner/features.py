"""
Build the per-edge feature table.

The machine learning model cannot look at a map; it needs a table of numbers.
This module turns every road segment in the graph into one row of ten
measurements describing how exposed and how awkward that segment is.

Everything is computed with NumPy arrays over all edges at once. Looping over
edges in Python and calling a geodesic distance function per edge would take
minutes on a graph with tens of thousands of edges; this takes under a second.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import config
import geo

# Mapping from OSM highway class to a single ordered number, where 0 is the
# biggest, best road and 4 is the smallest. Big roads are generally safer for
# a convoy: wider, better surfaced, fewer blind corners.
ROAD_CLASS = {
    "motorway": 0, "motorway_link": 0, "trunk": 0, "trunk_link": 0,
    "primary": 1, "primary_link": 1,
    "secondary": 2, "secondary_link": 2,
    "tertiary": 3, "tertiary_link": 3,
}
OTHER_ROAD_CLASS = 4   # residential, unclassified, service, anything else


def road_class_of(highway):
    """Return the 0-4 class number for one OSM highway tag."""
    return ROAD_CLASS.get(highway, OTHER_ROAD_CLASS)


def edge_midpoints(G):
    """
    Return the (lat, lon) midpoint of every edge, plus the edge keys.

    The midpoint is where we measure distances from. Using the midpoint rather
    than an endpoint matters for long segments: a road whose middle passes a
    threat zone is exposed even if both of its ends are clear.
    """
    keys, lats, lons = [], [], []
    for u, v, k, data in G.edges(keys=True, data=True):
        geometry = data.get("geometry")
        if geometry is not None:
            # OSMnx stores curved roads as a shapely LineString in (lon, lat).
            # interpolate(0.5, normalized=True) is the point halfway along it.
            point = geometry.interpolate(0.5, normalized=True)
            lat, lon = point.y, point.x
        else:
            # A straight edge: average the two junction coordinates.
            lat = (G.nodes[u]["y"] + G.nodes[v]["y"]) / 2.0
            lon = (G.nodes[u]["x"] + G.nodes[v]["x"]) / 2.0
        keys.append((u, v, k))
        lats.append(lat)
        lons.append(lon)
    return keys, np.array(lats), np.array(lons)


def _zone_arrays(zone_list):
    """Pack a list of zone dicts into local-metre arrays for fast maths."""
    if not zone_list:
        empty = np.zeros(0)
        return empty, empty, empty, empty
    lat = np.array([z["lat"] for z in zone_list])
    lon = np.array([z["lon"] for z in zone_list])
    x, y = geo.to_local_m(lat, lon)
    radius = np.array([z["radius_m"] for z in zone_list])
    intensity = np.array([z["intensity"] for z in zone_list])
    return x, y, radius, intensity


def threat_exposure(mid_x, mid_y, threats):
    """
    Compute dist_to_threat_m and zone_exposure for every edge midpoint.

    dist_to_threat_m: distance to the *edge* of the nearest threat circle, and
        0 when the midpoint is inside one.

    zone_exposure: a 0-1 number that fades out with distance. For each zone it
        is intensity * (1 - distance_to_centre / (1.5 * radius)), clipped at 0,
        and we keep the largest value over all zones. The 1.5 factor means risk
        does not stop dead at the circle's edge, which is more realistic and
        gives the router a gradient to follow.
    """
    zx, zy, zr, zi = _zone_arrays(threats)
    n_edges = len(mid_x)
    if len(zx) == 0:
        return np.full(n_edges, np.inf), np.zeros(n_edges)

    # Pairwise distance matrix, shape (n_edges, n_zones). At 8 km an 8-zone
    # problem is tiny, so a full matrix is the simplest correct approach.
    dx = mid_x[:, None] - zx[None, :]
    dy = mid_y[:, None] - zy[None, :]
    dist_to_centre = np.sqrt(dx * dx + dy * dy)

    # Distance to the circle's boundary, floored at 0 inside the circle.
    dist_to_boundary = np.maximum(dist_to_centre - zr[None, :], 0.0)
    dist_to_threat_m = dist_to_boundary.min(axis=1)

    falloff = 1.0 - dist_to_centre / (1.5 * zr[None, :])
    exposure = (zi[None, :] * np.clip(falloff, 0.0, None)).max(axis=1)

    return dist_to_threat_m, np.clip(exposure, 0.0, 1.0)


def inside_no_go(mid_x, mid_y, no_go):
    """Return a 0/1 array: is each edge midpoint inside a no-go circle?"""
    zx, zy, zr, _ = _zone_arrays(no_go)
    if len(zx) == 0:
        return np.zeros(len(mid_x), dtype=int)
    dx = mid_x[:, None] - zx[None, :]
    dy = mid_y[:, None] - zy[None, :]
    dist = np.sqrt(dx * dx + dy * dy)
    return (dist <= zr[None, :]).any(axis=1).astype(int)


def count_incidents_near(mid_x, mid_y, incidents, radius_m=None):
    """
    Count fictional past incidents within radius_m of each edge midpoint.

    A KD-tree answers "everything within r of this point" in roughly log time,
    so this stays fast even with thousands of incidents and tens of thousands
    of edges.
    """
    radius_m = radius_m or config.INCIDENT_RADIUS_M
    ix, iy = geo.to_local_m(incidents["lat"], incidents["lon"])
    tree = cKDTree(np.column_stack([ix, iy]))
    counts = tree.query_ball_point(
        np.column_stack([mid_x, mid_y]), r=radius_m, return_length=True
    )
    return np.asarray(counts, dtype=float)


def edge_features(G, zones, incidents):
    """
    Return a DataFrame with one row per edge (u, v, key).

    The index is a MultiIndex of (u, v, key) so that a score computed from this
    table can be written straight back onto the matching graph edge.
    """
    keys, lat, lon = edge_midpoints(G)
    mid_x, mid_y = geo.to_local_m(lat, lon)

    # --- plain attributes read off the graph -------------------------------
    length_m, road_cls, lanes, bridge_tunnel = [], [], [], []
    for u, v, k in keys:
        data = G.edges[u, v, k]
        length_m.append(float(data.get("length", 0.0)))
        road_cls.append(road_class_of(data.get("highway", "unclassified")))
        lanes.append(int(data.get("lanes", 2)))
        has_bridge = bool(data.get("bridge")) or bool(data.get("tunnel"))
        bridge_tunnel.append(int(has_bridge))

    length_m = np.array(length_m, dtype=float)
    road_cls = np.array(road_cls, dtype=int)
    lanes = np.array(lanes, dtype=int)
    bridge_tunnel = np.array(bridge_tunnel, dtype=int)

    low_class = (road_cls >= 3).astype(int)
    # Narrow: a single-lane road, or anything in the smallest road class.
    is_narrow = ((lanes <= 1) | (road_cls == OTHER_ROAD_CLASS)).astype(int)

    # --- threat geometry ---------------------------------------------------
    dist_to_threat_m, zone_exposure = threat_exposure(mid_x, mid_y, zones["threats"])
    in_no_go = inside_no_go(mid_x, mid_y, zones["no_go"])
    incidents_500m = count_incidents_near(mid_x, mid_y, incidents)

    # A midpoint can be arbitrarily far from every zone; cap the "infinite"
    # case so the column has no infinities for the model to choke on.
    dist_to_threat_m = np.where(
        np.isfinite(dist_to_threat_m), dist_to_threat_m, float(config.RADIUS_M * 2)
    )

    index = pd.MultiIndex.from_tuples(keys, names=["u", "v", "key"])
    df = pd.DataFrame(
        {
            "length_m": length_m,
            "road_class": road_cls,
            "low_class": low_class,
            "lanes": lanes,
            "is_narrow": is_narrow,
            "is_bridge_or_tunnel": bridge_tunnel,
            "dist_to_threat_m": dist_to_threat_m,
            "zone_exposure": zone_exposure,
            "incidents_500m": incidents_500m,
            # in_no_go is used to block edges in the router. It is deliberately
            # NOT a model feature: a no-go area is an order, not a prediction.
            "in_no_go": in_no_go,
            # Kept for drawing the risk heat layer on the map.
            "mid_lat": lat,
            "mid_lon": lon,
        },
        index=index,
    )

    assert not df.isna().any().any(), "feature table contains NaNs"
    return df
