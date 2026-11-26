"""
Sanity tests for the router and the feature pipeline.

These are not exhaustive unit tests; they check the properties that would
quietly ruin the demo if they broke:

  * the Safest route really is less risky than the Fastest one
  * no route ever enters a no-go area
  * risk changes between day and night
  * the cost formula and the recommendation rule behave as documented

Most tests run on a small hand-built grid graph, so they are fast and do not
need the downloaded road network. The tests that do need the real cached
graph are skipped automatically if build_all.py has not been run.
"""

import pickle
import sys
from pathlib import Path

import networkx as nx
import pytest

# Make the convoy_planner modules importable when pytest is run from the
# repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config          # noqa: E402
import features        # noqa: E402
import geo             # noqa: E402
import router          # noqa: E402
import synth_data      # noqa: E402


# ---------------------------------------------------------------------------
# A small synthetic graph, so the router tests need no downloaded data.
# ---------------------------------------------------------------------------

def build_grid(n=7, spacing_deg=0.004):
    """
    Build an n x n grid of roads around config.CENTER.

    The middle column is given a high risk score, so a risk-aware router has
    an obvious reason to detour around it. Edges are added in both directions
    because OSMnx graphs are directed.
    """
    G = nx.MultiDiGraph()
    G.graph["crs"] = "epsg:4326"
    lat0, lon0 = config.CENTER

    for i in range(n):
        for j in range(n):
            G.add_node(
                i * n + j,
                y=lat0 + (i - n // 2) * spacing_deg,
                x=lon0 + (j - n // 2) * spacing_deg,
            )

    def connect(a, b):
        length_m = float(
            geo.haversine_m(
                G.nodes[a]["y"], G.nodes[a]["x"], G.nodes[b]["y"], G.nodes[b]["x"]
            )
        )
        # The middle column is the "dangerous" one.
        on_middle = (a % n == n // 2) and (b % n == n // 2)
        risk = 0.9 if on_middle else 0.05
        for u, v in ((a, b), (b, a)):
            G.add_edge(
                u, v, 0,
                length=length_m,
                highway="residential",
                lanes=2,
                bridge=None,
                tunnel=None,
                speed_kmh=20.0,
                travel_time_s=length_m / (20.0 * 1000.0 / 3600.0),
                risk_day=risk,
                risk_night=min(1.0, risk + 0.05),
                in_no_go=0,
            )

    for i in range(n):
        for j in range(n):
            if j + 1 < n:
                connect(i * n + j, i * n + j + 1)
            if i + 1 < n:
                connect(i * n + j, (i + 1) * n + j)

    return router.add_cost_attributes(G)


@pytest.fixture(scope="module")
def grid():
    return build_grid()


# ---------------------------------------------------------------------------
# Cost formula
# ---------------------------------------------------------------------------

def test_cost_attribute_names():
    assert router.cost_attribute("Safest", night=False) == "cost_Safest_day"
    assert router.cost_attribute("Fastest", night=True) == "cost_Fastest_night"


def test_fastest_cost_equals_length(grid):
    """With alpha = 0 the cost must be exactly the segment length."""
    for u, v, data in grid.edges(data=True):
        assert data["cost_Fastest_day"] == pytest.approx(data["length"])


def test_safest_cost_penalises_risk(grid):
    """With alpha = 15 a risk-0.9 segment must cost far more than its length."""
    for _u, _v, data in grid.edges(data=True):
        if data["risk_day"] > 0.5:
            expected = data["length"] * (1 + config.MODES["Safest"] * data["risk_day"])
            assert data["cost_Safest_day"] == pytest.approx(expected)
            assert data["cost_Safest_day"] > data["length"] * 10


# ---------------------------------------------------------------------------
# Routing behaviour
# ---------------------------------------------------------------------------

def test_three_routes_returned(grid):
    start = (grid.nodes[0]["y"], grid.nodes[0]["x"])
    end_node = max(grid.nodes)
    end = (grid.nodes[end_node]["y"], grid.nodes[end_node]["x"])

    routes = router.find_routes(grid, start, end, night=False)
    assert [r["mode"] for r in routes] == list(config.MODES)
    for route in routes:
        assert len(route["nodes"]) >= 2
        assert len(route["points"]) >= 2
        assert route["distance_km"] > 0
        assert route["time_min"] > 0


def test_safest_is_less_risky_than_fastest(grid):
    """The headline claim of the whole project."""
    n = 7
    start_node, end_node = n // 2, n * (n - 1) + n // 2   # straight down the middle
    start = (grid.nodes[start_node]["y"], grid.nodes[start_node]["x"])
    end = (grid.nodes[end_node]["y"], grid.nodes[end_node]["x"])

    routes = {r["mode"]: r for r in router.find_routes(grid, start, end)}
    assert routes["Safest"]["mean_risk"] < routes["Fastest"]["mean_risk"]
    # Avoiding the risk has to cost something, or the comparison is trivial.
    assert routes["Safest"]["distance_km"] >= routes["Fastest"]["distance_km"]


def test_fastest_is_not_longer_than_safest(grid):
    """alpha = 0 minimises distance, so Fastest must be the shortest route."""
    start = (grid.nodes[0]["y"], grid.nodes[0]["x"])
    end_node = max(grid.nodes)
    end = (grid.nodes[end_node]["y"], grid.nodes[end_node]["x"])

    routes = {r["mode"]: r for r in router.find_routes(grid, start, end)}
    assert routes["Fastest"]["distance_km"] <= routes["Safest"]["distance_km"] + 1e-6


def test_no_go_edges_are_never_used():
    """Close the middle column entirely; no mode may pass through it."""
    G = build_grid()
    n = 7
    blocked = set()
    for u, v, k, data in G.edges(keys=True, data=True):
        if u % n == n // 2 and v % n == n // 2:
            data["in_no_go"] = 1
            blocked.add((u, v, k))
    assert blocked, "test setup failed to block any edges"

    start = (G.nodes[0]["y"], G.nodes[0]["x"])
    end_node = max(G.nodes)
    end = (G.nodes[end_node]["y"], G.nodes[end_node]["x"])

    for route in router.find_routes(G, start, end):
        for u, v in zip(route["nodes"][:-1], route["nodes"][1:]):
            assert not all(
                G.edges[u, v, k].get("in_no_go", 0) == 1 for k in G[u][v]
            ), f"route {route['mode']} used a no-go edge {u}->{v}"


def test_no_route_raises_clear_error():
    """A no-go wall across the graph must give an error, not a crash."""
    G = build_grid()
    n = 7
    # Block an entire row, cutting the grid in half.
    for u, v, _k, data in G.edges(keys=True, data=True):
        if (u // n == n // 2) or (v // n == n // 2):
            data["in_no_go"] = 1

    start = (G.nodes[0]["y"], G.nodes[0]["x"])
    end_node = max(G.nodes)
    end = (G.nodes[end_node]["y"], G.nodes[end_node]["x"])

    with pytest.raises(router.NoRouteError):
        router.find_routes(G, start, end)


def test_night_risk_differs_from_day(grid):
    start = (grid.nodes[0]["y"], grid.nodes[0]["x"])
    end_node = max(grid.nodes)
    end = (grid.nodes[end_node]["y"], grid.nodes[end_node]["x"])

    day = {r["mode"]: r for r in router.find_routes(grid, start, end, night=False)}
    night = {r["mode"]: r for r in router.find_routes(grid, start, end, night=True)}
    assert night["Safest"]["mean_risk"] > day["Safest"]["mean_risk"]


def test_identical_paths_are_flagged():
    """Two modes that return the same path must be labelled, not hidden."""
    G = build_grid()
    # With no risk anywhere, all three modes must agree.
    for _u, _v, data in G.edges(data=True):
        data["risk_day"] = 0.0
        data["risk_night"] = 0.0
    G = router.add_cost_attributes(G)

    start = (G.nodes[0]["y"], G.nodes[0]["x"])
    end_node = max(G.nodes)
    end = (G.nodes[end_node]["y"], G.nodes[end_node]["x"])

    routes = router.find_routes(G, start, end)
    assert routes[0]["same_as"] is None
    assert any(r["same_as"] == "Fastest" for r in routes[1:])


def test_same_start_and_end_raises(grid):
    point = (grid.nodes[0]["y"], grid.nodes[0]["x"])
    with pytest.raises(router.NoRouteError):
        router.find_routes(grid, point, point)


# ---------------------------------------------------------------------------
# Recommendation rule
# ---------------------------------------------------------------------------

def test_recommend_prefers_safest_when_cheap():
    routes = [
        {"mode": "Fastest", "time_min": 20, "distance_km": 8, "mean_risk": 0.5,
         "max_risk": 0.9, "high_risk_km": 2.0, "points": []},
        {"mode": "Balanced", "time_min": 22, "distance_km": 9, "mean_risk": 0.3,
         "max_risk": 0.6, "high_risk_km": 0.5, "points": []},
        {"mode": "Safest", "time_min": 24, "distance_km": 10, "mean_risk": 0.1,
         "max_risk": 0.3, "high_risk_km": 0.0, "points": []},
    ]
    mode, reason = router.recommend(routes)
    assert mode == "Safest"
    assert "%" in reason


def test_recommend_falls_back_to_balanced_when_safest_is_slow():
    routes = [
        {"mode": "Fastest", "time_min": 20, "distance_km": 8, "mean_risk": 0.5,
         "max_risk": 0.9, "high_risk_km": 2.0, "points": []},
        {"mode": "Balanced", "time_min": 24, "distance_km": 9, "mean_risk": 0.3,
         "max_risk": 0.6, "high_risk_km": 0.5, "points": []},
        {"mode": "Safest", "time_min": 60, "distance_km": 25, "mean_risk": 0.1,
         "max_risk": 0.3, "high_risk_km": 0.0, "points": []},
    ]
    mode, _reason = router.recommend(routes)
    assert mode == "Balanced"


def test_recommend_handles_safest_being_quicker():
    """
    "Fastest" minimises distance, not time, so the safest route is sometimes
    also the quicker one. The reason given must read sensibly, not say that
    it costs "-15% more" time.
    """
    routes = [
        {"mode": "Fastest", "time_min": 24, "distance_km": 8, "mean_risk": 0.5,
         "max_risk": 0.9, "high_risk_km": 2.0, "points": []},
        {"mode": "Balanced", "time_min": 21, "distance_km": 9, "mean_risk": 0.3,
         "max_risk": 0.6, "high_risk_km": 0.5, "points": []},
        {"mode": "Safest", "time_min": 20, "distance_km": 10, "mean_risk": 0.1,
         "max_risk": 0.3, "high_risk_km": 0.0, "points": []},
    ]
    mode, reason = router.recommend(routes)
    assert mode == "Safest"
    assert "quicker" in reason
    assert "-" not in reason.split("quicker")[0]


def test_why_this_route_mentions_the_trade_off():
    routes = [
        {"mode": "Fastest", "time_min": 20, "distance_km": 8, "mean_risk": 0.5,
         "max_risk": 0.9, "high_risk_km": 2.3, "points": []},
        {"mode": "Balanced", "time_min": 22, "distance_km": 9, "mean_risk": 0.3,
         "max_risk": 0.6, "high_risk_km": 0.5, "points": []},
        {"mode": "Safest", "time_min": 26, "distance_km": 10, "mean_risk": 0.1,
         "max_risk": 0.3, "high_risk_km": 0.0, "points": []},
    ]
    text = router.why_this_route(routes, "Safest")
    assert "km" in text and "minute" in text


# ---------------------------------------------------------------------------
# Synthetic data and features
# ---------------------------------------------------------------------------

def test_hidden_rule_increases_risk_with_exposure():
    """Sanity-check the planted pattern the model has to learn."""
    import pandas as pd

    low = pd.DataFrame([{
        "zone_exposure": 0.0, "incidents_500m": 0, "is_bridge_or_tunnel": 0,
        "is_narrow": 0, "low_class": 0,
    }])
    high = pd.DataFrame([{
        "zone_exposure": 1.0, "incidents_500m": 10, "is_bridge_or_tunnel": 1,
        "is_narrow": 1, "low_class": 1,
    }])
    p_low = synth_data.hidden_risk_probability(low, [0])[0]
    p_high = synth_data.hidden_risk_probability(high, [1])[0]
    assert 0.0 < p_low < p_high < 1.0
    assert p_high > 0.5 > p_low


def test_night_hours_classified_correctly():
    assert geo.is_night_hour(22)
    assert geo.is_night_hour(3)
    assert not geo.is_night_hour(12)
    assert not geo.is_night_hour(18)


def test_road_class_mapping():
    assert features.road_class_of("motorway") == 0
    assert features.road_class_of("primary") == 1
    assert features.road_class_of("residential") == 4
    assert features.road_class_of("something_unknown") == 4


def test_local_projection_roundtrip():
    lat, lon = 30.3400, 78.0600
    x, y = geo.to_local_m(lat, lon)
    back_lat, back_lon = geo.to_latlon(x, y)
    assert abs(float(back_lat) - lat) < 1e-9
    assert abs(float(back_lon) - lon) < 1e-9


# ---------------------------------------------------------------------------
# Tests against the real cached build (skipped if build_all.py has not run)
# ---------------------------------------------------------------------------

def _load_cached_graph():
    path = config.CACHE_DIR / config.SCORED_GRAPH_FILE
    if not path.exists():
        pytest.skip("run build_all.py first to test against the real road graph")
    with open(path, "rb") as handle:
        return pickle.load(handle)


def test_real_graph_has_risk_on_every_edge():
    G = _load_cached_graph()
    for _u, _v, data in G.edges(data=True):
        assert 0.0 <= data["risk_day"] <= 1.0
        assert 0.0 <= data["risk_night"] <= 1.0
        for mode in config.MODES:
            assert router.cost_attribute(mode, False) in data
            assert router.cost_attribute(mode, True) in data


def test_real_graph_preset_pair_routes():
    G = _load_cached_graph()
    names = list(config.PRESET_POINTS)
    start = config.PRESET_POINTS[names[0]]
    end = config.PRESET_POINTS[names[1]]

    routes = router.find_routes(G, start, end, night=False)
    assert len(routes) == len(config.MODES)
    by_mode = {r["mode"]: r for r in routes}
    # Safest must be no riskier than Fastest on real data.
    assert by_mode["Safest"]["mean_risk"] <= by_mode["Fastest"]["mean_risk"] + 1e-9


def test_real_routes_avoid_no_go_areas():
    G = _load_cached_graph()
    names = list(config.PRESET_POINTS)
    for start_name in names[:3]:
        for end_name in names[:3]:
            if start_name == end_name:
                continue
            routes = router.find_routes(
                G, config.PRESET_POINTS[start_name], config.PRESET_POINTS[end_name]
            )
            for route in routes:
                for u, v in zip(route["nodes"][:-1], route["nodes"][1:]):
                    usable = [
                        k for k in G[u][v]
                        if G.edges[u, v, k].get("in_no_go", 0) == 0
                    ]
                    assert usable, f"{route['mode']} crossed a no-go area"
