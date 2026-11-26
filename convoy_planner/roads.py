"""
Download, clean and cache the road network.

The road graph is the skeleton of the whole project: every later module adds
information to its edges. It is downloaded from OpenStreetMap exactly once and
then re-used from the cache, because the download is the slowest step.

An OSMnx graph is a networkx MultiDiGraph:
  * nodes are junctions, with x = longitude and y = latitude
  * edges are road segments, identified by a triple (u, v, key)
"""

import osmnx as ox

import config


def _first(value, default=None):
    """
    Reduce an OpenStreetMap tag to a single value.

    OSM tags are messy: a road that changes classification halfway along is
    tagged with a *list* such as ["primary", "secondary"]. Every later module
    expects a single value, so we keep the first one.
    """
    if value is None:
        return default
    if isinstance(value, (list, tuple)):
        return value[0] if len(value) > 0 else default
    return value


def _parse_lanes(value, default=2):
    """Turn the OSM `lanes` tag into an int, falling back to `default`."""
    value = _first(value, default)
    try:
        return int(float(value))
    except (TypeError, ValueError):
        # Tags like "2;3" or "unknown" land here.
        return default


def speed_for_highway(highway):
    """Look up the assumed convoy speed (km/h) for an OSM highway class."""
    highway = _first(highway, "")
    return config.CONVOY_SPEED_KMH.get(highway, config.DEFAULT_SPEED_KMH)


def clean_edges(G):
    """
    Normalise edge attributes and add convoy speed and travel time.

    After this runs, every edge is guaranteed to have:
      highway (str), lanes (int), bridge/tunnel (str or None),
      length (float, metres), speed_kmh (float), travel_time_s (float).
    """
    for _u, _v, data in G.edges(data=True):
        data["highway"] = _first(data.get("highway"), "unclassified")
        data["lanes"] = _parse_lanes(data.get("lanes"))
        data["bridge"] = _first(data.get("bridge"))
        data["tunnel"] = _first(data.get("tunnel"))
        data["name"] = _first(data.get("name"), "")

        # OSMnx always provides `length` in metres, but be defensive.
        length_m = float(data.get("length", 0.0) or 0.0)
        data["length"] = length_m

        speed_kmh = speed_for_highway(data["highway"])
        data["speed_kmh"] = float(speed_kmh)
        # metres / (km/h -> m/s) = seconds
        data["travel_time_s"] = length_m / (speed_kmh * 1000.0 / 3600.0)

    return G


def largest_component(G):
    """
    Keep only the largest strongly connected component.

    OSM extracts contain small clusters of road that are cut off by the edge of
    the download area. Routing between components is impossible, so we drop
    them now rather than failing later. "Strongly" connected means reachable in
    both directions, which is what a convoy needs since it must come back.
    """
    # OSMnx 2.x exposes this as ox.truncate.largest_component; 1.x used
    # ox.utils_graph.get_largest_component. Support whichever is installed.
    if hasattr(ox, "truncate") and hasattr(ox.truncate, "largest_component"):
        return ox.truncate.largest_component(G, strongly=True)
    return ox.utils_graph.get_largest_component(G, strongly=True)


def load_graph(force_download=False):
    """
    Return the cleaned road graph, downloading it only if it is not cached.

    Pass force_download=True to ignore the cache and fetch fresh data.

    Three sources are tried in order:
      1. cache/graph.graphml  - a graph built on an earlier run
      2. cache/region.osm     - roads fetched by tools/fetch_osm_xml.py, the
                                fallback for when Overpass is unavailable
      3. Overpass             - the normal download, via OSMnx
    """
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = config.CACHE_DIR / config.GRAPH_FILE

    xml_path = config.CACHE_DIR / "region.osm"

    if path.exists() and not force_download:
        print(f"Loading cached road graph from {path}")
        G = ox.load_graphml(path)
    elif xml_path.exists() and not force_download:
        # Offline fallback: tools/fetch_osm_xml.py downloaded the roads from
        # the OpenStreetMap API because Overpass was unavailable. Build the
        # graph from that file instead of going back to the network.
        print(f"Building road graph from {xml_path} (Overpass not needed)")
        G = ox.graph_from_xml(xml_path)
        G = largest_component(G)
        ox.save_graphml(G, path)
        print(f"Saved road graph to {path}")
    else:
        print(
            f"Downloading roads from OpenStreetMap: {config.RADIUS_M} m "
            f"around {config.CENTER} (this takes a minute or two)..."
        )
        # Overpass can be slow for a city-sized area; be patient with it.
        ox.settings.requests_timeout = 300
        if config.OVERPASS_URL:
            # Allow a mirror to be used when the default endpoint is blocked.
            ox.settings.overpass_url = config.OVERPASS_URL
            # Before downloading, OSMnx asks the endpoint's /api/status how
            # long it should wait. Most mirrors do not serve that endpoint, so
            # the probe hangs until it times out. Skip it: this build makes a
            # single query, so there is no rate limit to respect.
            ox.settings.overpass_rate_limit = False
            print(f"Using Overpass endpoint {config.OVERPASS_URL}")
        G = ox.graph_from_point(
            config.CENTER,
            dist=config.RADIUS_M,
            network_type=config.NETWORK_TYPE,
        )
        G = largest_component(G)
        ox.save_graphml(G, path)
        print(f"Saved road graph to {path}")

    # Always clean: a graph reloaded from GraphML comes back with string
    # attributes, so speeds and travel times must be recomputed.
    G = clean_edges(G)
    print(f"Road graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


if __name__ == "__main__":
    # Running this file on its own downloads and caches the graph.
    load_graph()
