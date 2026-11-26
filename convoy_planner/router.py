"""
A* route search over the risk-scored road graph.

The router answers: what is the cheapest way from A to B, where "cheapest"
depends on how much the commander cares about risk?

Cost of one road segment:

    cost = length_m * (1 + alpha * risk)

alpha comes from config.MODES. With alpha = 0 the cost is just the distance,
so the search returns the shortest route. Note that "Fastest" therefore means
*shortest*: because convoy speed depends on road class, a shorter route down
small roads is occasionally slower than a longer one on a main road. The table
reports the real convoy time for every mode, so the comparison stays honest. With alpha = 15 a maximum-risk
segment costs sixteen times its length, so the search will happily travel
fifteen extra kilometres to avoid one risky kilometre.

Because cost is always >= length_m, straight-line distance is an admissible
A* heuristic: it can never overestimate the true remaining cost, which is the
condition for A* to return a genuinely optimal route.
"""

import math

import networkx as nx
import numpy as np
import osmnx as ox

import config
import geo


class NoRouteError(Exception):
    """Raised when no legal route exists between the two points."""


def cost_attribute(mode, night):
    """
    Name of the precomputed edge attribute for one mode and time of day.

    e.g. ("Safest", night=True) -> "cost_Safest_night". build_all.py writes
    these onto every edge so that routing only has to pass a string to
    networkx, which is much faster than a Python cost callback.
    """
    return f"cost_{mode}_{'night' if night else 'day'}"


def add_cost_attributes(G):
    """
    Precompute the six cost attributes (3 modes x day/night) on every edge.

    Called once by build_all.py, after the risk scores are in place.
    """
    for _u, _v, data in G.edges(data=True):
        length_m = float(data.get("length", 0.0))
        for mode, alpha in config.MODES.items():
            for night in (False, True):
                risk = float(data["risk_night" if night else "risk_day"])
                data[cost_attribute(mode, night)] = length_m * (1.0 + alpha * risk)
    return G


def passable_graph(G):
    """
    Return a view of the graph with every no-go edge removed.

    `subgraph_view` is a filtered window onto the same graph: it copies
    nothing, so this is cheap even on a large network. All three modes route
    on this view, because a no-go area is an absolute restriction, not a
    preference that a "Fastest" setting is allowed to override.
    """
    def edge_is_allowed(u, v, k):
        return int(G.edges[u, v, k].get("in_no_go", 0)) == 0

    return nx.subgraph_view(G, filter_edge=edge_is_allowed)


def _heuristic(G):
    """
    Build the A* heuristic: straight-line distance in metres between nodes.

    networkx calls the heuristic as h(current_node, target_node).
    """
    def h(u, v):
        return float(
            geo.haversine_m(
                G.nodes[u]["y"], G.nodes[u]["x"],
                G.nodes[v]["y"], G.nodes[v]["x"],
            )
        )
    return h


def _cheapest_parallel_edge(G, u, v, weight):
    """
    Pick the cheapest of several roads joining the same two junctions.

    A MultiDiGraph can hold parallel edges (a slip road beside a main road,
    for instance). networkx's A* already costs the cheapest one, so when we
    walk the path to collect geometry and statistics we must pick the same one.
    """
    best_key, best_cost = None, math.inf
    for k, data in G[u][v].items():
        cost = float(data.get(weight, math.inf))
        if cost < best_cost:
            best_key, best_cost = k, cost
    return best_key


def route_points(G, nodes, weight):
    """
    Turn a list of node ids into a list of (lat, lon) points for drawing.

    Curved roads are stored by OSMnx as a shapely LineString in the edge's
    `geometry` attribute. Using it instead of just the two junctions is what
    makes the drawn route follow the real bends of the road.
    """
    points = [(G.nodes[nodes[0]]["y"], G.nodes[nodes[0]]["x"])]

    for u, v in zip(nodes[:-1], nodes[1:]):
        k = _cheapest_parallel_edge(G, u, v, weight)
        data = G.edges[u, v, k]
        geometry = data.get("geometry")
        if geometry is not None:
            # shapely stores (lon, lat); folium wants (lat, lon). Skip the
            # first coordinate, which duplicates the previous point.
            coords = [(y, x) for x, y in geometry.coords]
            if coords and coords[0] != points[-1]:
                # The stored line may run from v to u; flip it if so.
                if coords[-1] == points[-1]:
                    coords = coords[::-1]
            points.extend(coords[1:])
        else:
            points.append((G.nodes[v]["y"], G.nodes[v]["x"]))

    return points


def route_stats(G, nodes, weight, night):
    """
    Measure one route: how far, how long, and how risky.

    Mean risk is weighted by segment length, not a plain average over
    segments. Without that, a 20 m side street would count as much as a 2 km
    stretch of highway and the number would be meaningless.
    """
    risk_key = "risk_night" if night else "risk_day"

    total_m = 0.0
    total_s = 0.0
    risk_times_length = 0.0
    max_risk = 0.0
    high_risk_m = 0.0
    bridges = 0

    for u, v in zip(nodes[:-1], nodes[1:]):
        k = _cheapest_parallel_edge(G, u, v, weight)
        data = G.edges[u, v, k]

        length_m = float(data.get("length", 0.0))
        risk = float(data.get(risk_key, 0.0))

        total_m += length_m
        total_s += float(data.get("travel_time_s", 0.0))
        risk_times_length += risk * length_m
        max_risk = max(max_risk, risk)
        if risk >= config.HIGH_RISK:
            high_risk_m += length_m
        if data.get("bridge") or data.get("tunnel"):
            bridges += 1

    return {
        "distance_km": total_m / 1000.0,
        "time_min": total_s / 60.0,
        "mean_risk": (risk_times_length / total_m) if total_m > 0 else 0.0,
        "max_risk": max_risk,
        "high_risk_km": high_risk_m / 1000.0,
        "bridges_tunnels": bridges,
    }


def snap_to_node(G, latlon):
    """
    Find the junction nearest to a clicked point.

    Note the argument order: nearest_nodes takes X = longitude and
    Y = latitude, which is the opposite of the (lat, lon) pairs used
    everywhere else in this project.
    """
    lat, lon = latlon
    return ox.distance.nearest_nodes(G, X=lon, Y=lat)


def find_routes(G, start_latlon, end_latlon, night=False):
    """
    Find one route per mode between two points.

    Returns a list of dicts, one per mode in config.MODES order, each with:
    mode, nodes, points, the statistics from route_stats, and a
    `same_as` field naming an earlier mode when the path is identical.

    Raises NoRouteError if the two points cannot be connected without
    entering a no-go area.
    """
    # Route on the filtered graph so no mode can pass through a no-go area.
    # Snapping must use the same filtered graph: otherwise a click could land
    # on a junction that only no-go roads reach, and every search would fail.
    H = passable_graph(G)

    # A node with no usable edges left cannot be a start or end point.
    reachable = [n for n in H.nodes if H.degree(n) > 0]
    if not reachable:
        raise NoRouteError("The road network is empty once no-go areas are removed.")
    H_snap = H.subgraph(reachable)

    start = snap_to_node(H_snap, start_latlon)
    end = snap_to_node(H_snap, end_latlon)

    if start == end:
        raise NoRouteError(
            "Start and end snap to the same junction. Pick points further apart."
        )

    heuristic = _heuristic(G)
    routes = []
    seen_paths = {}

    for mode in config.MODES:
        weight = cost_attribute(mode, night)
        try:
            nodes = nx.astar_path(H, start, end, heuristic=heuristic, weight=weight)
        except nx.NetworkXNoPath:
            raise NoRouteError(
                "No route avoids the no-go areas between these two points. "
                "Try points that are not cut off by a closed area."
            )
        except nx.NodeNotFound:
            raise NoRouteError("One of the points is not on the road network.")

        route = {
            "mode": mode,
            "nodes": nodes,
            "points": route_points(H, nodes, weight),
            "same_as": None,
        }
        route.update(route_stats(H, nodes, weight, night))

        # Flag duplicates rather than hiding them: it is honest, and it is
        # informative that, say, the Balanced route is already the fastest one.
        signature = tuple(nodes)
        if signature in seen_paths:
            route["same_as"] = seen_paths[signature]
        else:
            seen_paths[signature] = mode

        routes.append(route)

    return routes


def recommend(routes):
    """
    Choose which route to recommend, and say why in one line.

    The rule: take the Safest route, unless it costs more than
    MAX_SAFEST_TIME_PENALTY extra travel time compared with the Fastest, in
    which case fall back to Balanced. A route nobody would actually drive is
    not a useful recommendation.
    """
    by_mode = {r["mode"]: r for r in routes}
    fastest = by_mode.get("Fastest")
    safest = by_mode.get("Safest")
    balanced = by_mode.get("Balanced")

    if fastest is None or safest is None:
        return routes[0]["mode"], "Only one route mode was available."

    if fastest["time_min"] <= 0:
        return "Safest", "Routes are too short to compare times; defaulting to Safest."

    penalty = (safest["time_min"] - fastest["time_min"]) / fastest["time_min"]
    limit = config.MAX_SAFEST_TIME_PENALTY

    if penalty < 0:
        # This can happen: "Fastest" minimises distance, and because convoy
        # speed depends on road class, the shortest route is not always the
        # quickest one. When the safest route is also quicker, take it.
        return "Safest", (
            f"Safest is actually {abs(penalty):.0%} quicker than Fastest here "
            f"(the shortest route uses slower, smaller roads), so there is no "
            f"reason not to take it."
        )

    if penalty <= limit:
        return "Safest", (
            f"Safest costs only {penalty:.0%} more travel time than Fastest "
            f"(limit {limit:.0%}), so the lowest-risk route is worth taking."
        )

    if balanced is not None:
        return "Balanced", (
            f"Safest would take {penalty:.0%} longer than Fastest, over the "
            f"{limit:.0%} limit, so Balanced is the better compromise."
        )

    return "Fastest", "Safest is too slow and no Balanced route is available."


def _plural(value, singular, plural=None):
    """Format a number with the right word: "1 minute", "5 minutes"."""
    plural = plural or (singular + "s")
    return f"{value:.0f} {singular if round(value) == 1 else plural}"


def why_this_route(routes, recommended_mode, zones=None):
    """
    Explain the recommendation in plain language, for the demo audience.

    Compares the recommended route against the Fastest one and describes the
    trade-off in kilometres and minutes rather than in model probabilities.
    """
    by_mode = {r["mode"]: r for r in routes}
    chosen = by_mode[recommended_mode]
    fastest = by_mode.get("Fastest", chosen)

    if recommended_mode == "Fastest":
        return (
            f"The fastest route is also the recommended one: "
            f"{chosen['distance_km']:.1f} km, {chosen['time_min']:.0f} min, "
            f"mean risk {chosen['mean_risk']:.2f}."
        )

    risk_removed = fastest["high_risk_km"] - chosen["high_risk_km"]
    extra_minutes = chosen["time_min"] - fastest["time_min"]
    extra_km = chosen["distance_km"] - fastest["distance_km"]

    parts = []
    if risk_removed > 0.05:
        nearest = _nearest_zone_name(chosen, fastest, zones)
        near_text = f" near {nearest}" if nearest else ""
        parts.append(
            f"avoids {risk_removed:.1f} km of high-risk road{near_text}"
        )
    if chosen["mean_risk"] < fastest["mean_risk"] - 0.005:
        drop = (1 - chosen["mean_risk"] / max(fastest["mean_risk"], 1e-9)) * 100
        parts.append(f"cuts average risk by {drop:.0f}%")
    if chosen["max_risk"] < fastest["max_risk"] - 0.01:
        parts.append(
            f"lowers the worst segment from {fastest['max_risk']:.2f} "
            f"to {chosen['max_risk']:.2f}"
        )

    if not parts:
        parts.append("matches the fastest route on risk")

    cost = []
    if extra_minutes > 0.5:
        cost.append("an extra " + _plural(extra_minutes, "minute"))
    if extra_km > 0.05:
        cost.append(f"{extra_km:.1f} extra km")
    cost_text = " and ".join(cost) if cost else "no extra travel time"

    return (
        f"The {recommended_mode} route "
        + ", ".join(parts)
        + f", at the cost of {cost_text}."
    )


def _nearest_zone_name(chosen, fastest, zones):
    """
    Name the threat zone the detour is avoiding, if one stands out.

    Looks for the threat zone closest to the fastest route's path, since that
    is the hazard the recommended route is steering around.
    """
    if not zones or not zones.get("threats"):
        return None

    points = np.array(fastest["points"])
    if len(points) == 0:
        return None
    px, py = geo.to_local_m(points[:, 0], points[:, 1])

    best_zone, best_dist = None, math.inf
    for zone in zones["threats"]:
        zx, zy = geo.to_local_m(zone["lat"], zone["lon"])
        dist = float(np.min(np.sqrt((px - zx) ** 2 + (py - zy) ** 2)))
        if dist < best_dist:
            best_zone, best_dist = zone, dist

    # Only name a zone if the fastest route genuinely came close to it.
    if best_zone is not None and best_dist <= best_zone["radius_m"] * 1.5:
        # "a reported hostile activity zone" / "an ambush-prone stretch zone"
        article = "an" if best_zone["threat_type"][0].lower() in "aeiou" else "a"
        return f"{article} {best_zone['threat_type']} zone ({best_zone['id']})"
    return None
