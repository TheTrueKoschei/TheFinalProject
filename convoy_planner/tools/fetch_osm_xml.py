"""
Offline fallback: fetch road data from the OpenStreetMap API instead of Overpass.

You should not normally need this. `build_all.py` downloads roads through
Overpass, which is the right tool for the job. But Overpass is a free shared
service: it is sometimes overloaded, rate-limited, or blocked by a university
or corporate network, and then the build cannot start at all.

This script gets the same roads from a different place — the main OpenStreetMap
API at api.openstreetmap.org — which serves plain map extracts quickly and is
rarely blocked. It writes `cache/region.osm`, and `roads.py` picks that file up
automatically on the next build.

    python tools/fetch_osm_xml.py
    python build_all.py

How it works: the OSM API caps each request at 50,000 nodes, far less than a
city, so the region is split into a grid of small tiles and fetched one at a
time. Each response contains every building, shop and footpath as well as the
roads, so we keep only the drivable ways and the nodes they use. That is what
keeps the merged file small enough to parse.
"""

import sys
import time
from pathlib import Path
from xml.etree import ElementTree

import requests

# Make the convoy_planner modules importable when run from the tools folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import geo     # noqa: E402

OSM_API = "https://api.openstreetmap.org/api/0.6/map"

# Be a good citizen: identify the client, and pause between requests.
HEADERS = {"User-Agent": "convoy-route-planner/1.0 (academic project; OSMnx)"}
PAUSE_S = 1.0

# Highway values a motor vehicle cannot or should not use. This mirrors the
# filter OSMnx applies for network_type="drive", so the resulting graph matches
# what the normal Overpass download would have produced.
EXCLUDED_HIGHWAY = {
    "abandoned", "bridleway", "bus_guideway", "construction", "corridor",
    "cycleway", "elevator", "escalator", "footway", "no", "path", "pedestrian",
    "planned", "platform", "proposed", "raceway", "razed", "rest_area",
    "service", "services", "steps", "track",
}
EXCLUDED_SERVICE = {
    "alley", "driveway", "emergency_access", "parking", "parking_aisle", "private",
}

# Tiles per side. 12 x 12 keeps each request well under the API's node cap for
# a city-sized region; raise it if a tile ever comes back as "too many nodes".
TILES_PER_SIDE = 12


def region_bbox():
    """
    Return (min_lat, min_lon, max_lat, max_lon) for the configured region.

    This is the same square OSMnx would request: CENTER plus and minus
    RADIUS_M in each direction.
    """
    lat0, lon0 = config.CENTER
    lat_span = config.RADIUS_M / geo.M_PER_DEG_LAT
    lon_span = config.RADIUS_M / geo._m_per_deg_lon(lat0)
    return (lat0 - lat_span, lon0 - lon_span, lat0 + lat_span, lon0 + lon_span)


def tiles(bbox, n=TILES_PER_SIDE):
    """Split the bounding box into an n x n grid of smaller boxes."""
    min_lat, min_lon, max_lat, max_lon = bbox
    lat_step = (max_lat - min_lat) / n
    lon_step = (max_lon - min_lon) / n
    for i in range(n):
        for j in range(n):
            yield (
                min_lat + i * lat_step,
                min_lon + j * lon_step,
                min_lat + (i + 1) * lat_step,
                min_lon + (j + 1) * lon_step,
            )


def is_drivable(way):
    """
    Decide whether one OSM way is a road a convoy could drive on.

    `way` is an XML element. Its tags are <tag k="..." v="..."/> children.
    """
    tags = {tag.get("k"): tag.get("v") for tag in way.findall("tag")}

    highway = tags.get("highway")
    if highway is None or highway in EXCLUDED_HIGHWAY:
        return False
    if tags.get("area") == "yes":
        return False
    if tags.get("access") == "private":
        return False
    if tags.get("motor_vehicle") == "no" or tags.get("motorcar") == "no":
        return False
    if tags.get("service") in EXCLUDED_SERVICE:
        return False
    return True


def fetch_tile(box):
    """Download one tile and return its parsed XML root, or None on failure."""
    min_lat, min_lon, max_lat, max_lon = box
    # Note the order the API wants: left, bottom, right, top - that is
    # (min_lon, min_lat, max_lon, max_lat), longitude first.
    params = {"bbox": f"{min_lon},{min_lat},{max_lon},{max_lat}"}
    try:
        response = requests.get(OSM_API, params=params, headers=HEADERS, timeout=120)
    except requests.RequestException as error:
        print(f"    request failed: {type(error).__name__}")
        return None

    if response.status_code == 400:
        # Almost always "too many nodes": this tile needs to be smaller.
        print("    tile too dense - raise TILES_PER_SIDE and try again")
        return None
    if response.status_code != 200:
        print(f"    HTTP {response.status_code}")
        return None

    return ElementTree.fromstring(response.content)


def main():
    bbox = region_bbox()
    boxes = list(tiles(bbox))
    print(
        f"Fetching roads for {config.RADIUS_M} m around {config.CENTER}\n"
        f"  bounding box: {bbox}\n"
        f"  {len(boxes)} tiles, about {PAUSE_S:.0f}s apart - expect a few minutes\n"
    )

    # Collect ways and nodes by id so that tiles overlapping at their edges
    # contribute each element only once.
    ways = {}
    nodes = {}
    failures = 0

    for index, box in enumerate(boxes, start=1):
        root = fetch_tile(box)
        if root is None:
            failures += 1
            time.sleep(PAUSE_S)
            continue

        tile_nodes = {node.get("id"): node for node in root.findall("node")}
        kept = 0
        for way in root.findall("way"):
            if not is_drivable(way):
                continue
            ways[way.get("id")] = way
            kept += 1
            # Keep every node this road passes through, including ones that
            # fall outside the tile: the API supplies them for exactly this.
            for ref in way.findall("nd"):
                node_id = ref.get("ref")
                if node_id in tile_nodes:
                    nodes[node_id] = tile_nodes[node_id]

        print(
            f"  [{index:3d}/{len(boxes)}] +{kept:4d} roads  "
            f"(total {len(ways)} roads, {len(nodes)} nodes)"
        )
        time.sleep(PAUSE_S)

    if not ways:
        print("\nNo roads downloaded. Check your internet connection.")
        return 1

    # Drop any way whose nodes we never received, which would otherwise make
    # OSMnx fail while building the graph.
    complete = {
        way_id: way
        for way_id, way in ways.items()
        if all(ref.get("ref") in nodes for ref in way.findall("nd"))
    }
    dropped = len(ways) - len(complete)
    if dropped:
        print(f"\nDropped {dropped} roads with missing nodes (tile edges).")

    # --- write one merged .osm file ---------------------------------------
    osm = ElementTree.Element("osm", {"version": "0.6", "generator": "fetch_osm_xml.py"})
    for node in nodes.values():
        osm.append(node)
    for way in complete.values():
        osm.append(way)

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.CACHE_DIR / "region.osm"
    ElementTree.ElementTree(osm).write(out_path, encoding="utf-8", xml_declaration=True)

    size_mb = out_path.stat().st_size / 1e6
    print(
        f"\nWrote {out_path}  ({size_mb:.1f} MB, "
        f"{len(complete)} roads, {len(nodes)} nodes)"
    )
    if failures:
        print(f"{failures} of {len(boxes)} tiles failed; the region may have gaps.")
    print("\nNow run:  python build_all.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
