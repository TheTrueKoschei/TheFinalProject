"""
Streamlit interface for the AI Convoy Route Planner.

A Google-Maps-like page: a big map, start and end inputs in the sidebar, and
three route options to compare.

This file only *reads* from cache/. It never downloads road data and never
trains the model, so it starts in a second or two. Run build_all.py first.

    streamlit run app.py
"""

import json
import pickle

import altair as alt
import folium
import pandas as pd
import streamlit as st
from folium.plugins import PolyLineTextPath
from streamlit_folium import st_folium

import config
import router
import synth_data

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Convoy Route Planner",
    page_icon="🛡️",
    layout="wide",
)

# Colour for each route mode, matching the map polylines to the table.
MODE_COLORS = {"Fastest": "#2563eb", "Balanced": "#7c3aed", "Safest": "#16a34a"}


# ---------------------------------------------------------------------------
# Loading cached data (done once per session, not per interaction)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading road network and risk model...")
def load_everything():
    """
    Load the scored graph, zones and metrics from cache/.

    @st.cache_resource keeps these in memory across Streamlit reruns. Without
    it, every click on the map would reload a multi-megabyte graph.
    """
    graph_path = config.CACHE_DIR / config.SCORED_GRAPH_FILE
    threats_path = config.CACHE_DIR / config.THREATS_FILE
    metrics_path = config.CACHE_DIR / config.METRICS_FILE

    missing = [
        p.name for p in (graph_path, threats_path, metrics_path) if not p.exists()
    ]
    if missing:
        return None, None, None, missing

    with open(graph_path, "rb") as handle:
        G = pickle.load(handle)
    zones = synth_data.load_zones(threats_path)
    metrics = json.loads(metrics_path.read_text())
    return G, zones, metrics, []


G, ZONES, METRICS, MISSING = load_everything()

if MISSING:
    st.title("🛡️ AI Convoy Route Planner")
    st.error(
        "Cached build files are missing: " + ", ".join(MISSING) + "\n\n"
        "Run `python build_all.py` first (it downloads the road network, "
        "generates the synthetic threat data and trains the risk model)."
    )
    st.stop()


# ---------------------------------------------------------------------------
# Session state: the clicked start and end points survive reruns
# ---------------------------------------------------------------------------

# st_folium reruns the whole script on every map interaction, so anything that
# must persist between clicks has to live in st.session_state.
st.session_state.setdefault("start", None)
st.session_state.setdefault("end", None)
st.session_state.setdefault("routes", None)
st.session_state.setdefault("route_error", None)
st.session_state.setdefault("routed_at_night", False)


def reset_points():
    """Clear both points and any routes drawn from them."""
    st.session_state.update(start=None, end=None, routes=None, route_error=None)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Convoy route")
    st.caption(
        "All threat data shown is **SYNTHETIC** — randomly generated for this "
        "demonstration. It does not represent any real position or incident."
    )

    input_mode = st.radio(
        "How do you want to set the points?",
        ["Click on the map", "Pick preset points"],
        help="Clicking is the normal way; presets are a reliable fallback.",
    )

    if input_mode == "Pick preset points":
        names = list(config.PRESET_POINTS)
        start_name = st.selectbox("Start", names, index=0)
        end_name = st.selectbox("End", names, index=1)
        st.session_state.start = config.PRESET_POINTS[start_name]
        st.session_state.end = config.PRESET_POINTS[end_name]
    else:
        st.caption("First click sets the **start**, second sets the **end**.")

    st.divider()

    time_of_day = st.radio(
        "Time of day",
        ["Day", "Night"],
        horizontal=True,
        help="Night raises predicted risk: the model was trained with an "
             "is_night feature, and the synthetic incidents cluster at night.",
    )
    night = time_of_day == "Night"

    show_zones = st.checkbox("Show threat zones", value=True)
    show_heat = st.checkbox(
        "Show risk heat layer", value=False,
        help="Colours every road green to red by predicted risk. Slower to draw.",
    )
    dark_map = st.checkbox("Dark map", value=False)

    st.divider()

    find = st.button("Find routes", type="primary", use_container_width=True)
    st.button("Reset points", on_click=reset_points, use_container_width=True)

    start, end = st.session_state.start, st.session_state.end
    st.write("**Start:**", f"{start[0]:.4f}, {start[1]:.4f}" if start else "not set")
    st.write("**End:**", f"{end[0]:.4f}, {end[1]:.4f}" if end else "not set")


# ---------------------------------------------------------------------------
# Run the router when asked
# ---------------------------------------------------------------------------

if find:
    if not st.session_state.start or not st.session_state.end:
        st.session_state.route_error = "Set both a start and an end point first."
        st.session_state.routes = None
    else:
        try:
            with st.spinner("Searching for routes..."):
                st.session_state.routes = router.find_routes(
                    G, st.session_state.start, st.session_state.end, night=night
                )
            st.session_state.route_error = None
            st.session_state.routed_at_night = night
        except router.NoRouteError as error:
            st.session_state.routes = None
            st.session_state.route_error = str(error)

routes = st.session_state.routes


# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------

def risk_color(risk):
    """Green through yellow to red, for the risk heat layer."""
    if risk < 0.2:
        return "#16a34a"
    if risk < 0.4:
        return "#84cc16"
    if risk < 0.6:
        return "#eab308"
    if risk < 0.8:
        return "#f97316"
    return "#dc2626"


def build_map():
    """Assemble the folium map: tiles, zones, optional heat layer, routes."""
    fmap = folium.Map(location=list(config.CENTER), zoom_start=13, tiles="OpenStreetMap")

    if dark_map:
        # Dark "military" look. The obvious choice would be CartoDB's
        # dark_matter tiles, but those now need an API key, so instead we
        # invert the ordinary OpenStreetMap tiles with a CSS filter. The
        # filter is applied to the tile pane only, so the threat zones,
        # routes and markers drawn on top keep their real colours.
        fmap.get_root().header.add_child(
            folium.Element(
                "<style>.leaflet-tile-pane{"
                "filter: invert(1) hue-rotate(180deg) brightness(0.92) contrast(0.92);"
                "}</style>"
            )
        )

    # --- threat and no-go zones -------------------------------------------
    if show_zones:
        for zone in ZONES["threats"]:
            folium.Circle(
                location=[zone["lat"], zone["lon"]],
                radius=zone["radius_m"],
                color="#f97316",
                weight=2,
                fill=True,
                fill_opacity=0.18,
                popup=folium.Popup(
                    f"<b>{zone['id']} — SYNTHETIC</b><br>"
                    f"Type: {zone['threat_type']}<br>"
                    f"Intensity: {zone['intensity']:.2f}<br>"
                    f"Radius: {zone['radius_m']:.0f} m",
                    max_width=260,
                ),
            ).add_to(fmap)

        for zone in ZONES["no_go"]:
            folium.Circle(
                location=[zone["lat"], zone["lon"]],
                radius=zone["radius_m"],
                color="#dc2626",
                weight=3,
                fill=True,
                fill_opacity=0.45,
                popup=folium.Popup(
                    f"<b>{zone['id']} — NO-GO (SYNTHETIC)</b><br>"
                    f"Closed to convoy traffic.<br>"
                    f"Radius: {zone['radius_m']:.0f} m",
                    max_width=260,
                ),
            ).add_to(fmap)

    # --- risk heat layer ---------------------------------------------------
    if show_heat:
        risk_key = "risk_night" if night else "risk_day"

        # Only the riskiest roads are drawn - see HEAT_MIN_RISK in config.py
        # for why. Sorting by risk and cutting at the cap means the cut always
        # removes the least interesting segments first.
        risky = [
            (float(data.get(risk_key, 0.0)), u, v, data)
            for u, v, data in G.edges(data=True)
            if float(data.get(risk_key, 0.0)) >= config.HEAT_MIN_RISK
        ]
        risky.sort(key=lambda row: row[0], reverse=True)
        risky = risky[: config.HEAT_MAX_SEGMENTS]

        layer = folium.FeatureGroup(name="Risk heat")
        for risk, u, v, data in risky:
            geometry = data.get("geometry")
            if geometry is not None:
                points = [(y, x) for x, y in geometry.coords]
            else:
                points = [
                    (G.nodes[u]["y"], G.nodes[u]["x"]),
                    (G.nodes[v]["y"], G.nodes[v]["x"]),
                ]
            folium.PolyLine(
                points, color=risk_color(risk), weight=3, opacity=0.7
            ).add_to(layer)
        layer.add_to(fmap)
        heat_note = (
            f"Risk heat layer: {len(risky):,} roads at or above "
            f"risk {config.HEAT_MIN_RISK}"
            + (" (capped)" if len(risky) == config.HEAT_MAX_SEGMENTS else "")
            + ". Lower-risk roads are left unpainted."
        )
        st.session_state["heat_note"] = heat_note

    # --- routes ------------------------------------------------------------
    if routes:
        recommended, _reason = router.recommend(routes)
        # Draw in reverse so the recommended route ends up on top.
        for route in reversed(routes):
            is_recommended = route["mode"] == recommended
            line = folium.PolyLine(
                route["points"],
                color=MODE_COLORS[route["mode"]],
                weight=9 if is_recommended else 5,
                opacity=0.95 if is_recommended else 0.65,
                tooltip=(
                    f"{route['mode']}: {route['distance_km']:.1f} km, "
                    f"{route['time_min']:.0f} min, "
                    f"mean risk {route['mean_risk']:.2f}"
                ),
            )
            line.add_to(fmap)
            if is_recommended:
                # Little arrows showing the direction of travel.
                PolyLineTextPath(
                    line, "   ➤   ", repeat=True, offset=4,
                    attributes={"fill": MODE_COLORS[route["mode"]], "font-size": "14"},
                ).add_to(fmap)

    # --- start and end markers --------------------------------------------
    if st.session_state.start:
        folium.Marker(
            list(st.session_state.start),
            tooltip="Start",
            icon=folium.Icon(color="green", icon="play"),
        ).add_to(fmap)
    if st.session_state.end:
        folium.Marker(
            list(st.session_state.end),
            tooltip="Destination",
            icon=folium.Icon(color="red", icon="flag"),
        ).add_to(fmap)

    return fmap


st.title("🛡️ AI Convoy Route Planner")
st.caption(
    f"Lowest-risk road routing for a military convoy · "
    f"region centred on {config.CENTER[0]:.4f}, {config.CENTER[1]:.4f} · "
    f"**all threat data is synthetic**"
)

if st.session_state.route_error:
    st.warning(st.session_state.route_error)

# returned_objects limits what st_folium sends back to Python, which cuts the
# number of script reruns down to the clicks we actually care about.
map_state = st_folium(
    build_map(),
    height=600,
    use_container_width=True,
    returned_objects=["last_clicked"],
    key="convoy_map",
)

if show_heat and st.session_state.get("heat_note"):
    st.caption(st.session_state["heat_note"])

# --- handle a click on the map ---------------------------------------------
if input_mode == "Click on the map" and map_state and map_state.get("last_clicked"):
    clicked = (
        map_state["last_clicked"]["lat"],
        map_state["last_clicked"]["lng"],
    )
    # Ignore a repeat of the same click, which st_folium resends on rerun.
    if clicked != st.session_state.get("last_handled_click"):
        st.session_state["last_handled_click"] = clicked
        if st.session_state.start is None:
            st.session_state.start = clicked
        elif st.session_state.end is None:
            st.session_state.end = clicked
        else:
            # Both already set: start a new pair from this click.
            st.session_state.update(start=clicked, end=None, routes=None)
        st.rerun()


# ---------------------------------------------------------------------------
# Route comparison
# ---------------------------------------------------------------------------

if routes:
    recommended, reason = router.recommend(routes)

    if st.session_state.routed_at_night != night:
        st.info(
            "Time of day changed since these routes were found. "
            "Press **Find routes** again to re-plan."
        )

    st.subheader("Route options")

    table = pd.DataFrame(
        [
            {
                "Route": route["mode"] + (" ★" if route["mode"] == recommended else ""),
                "Distance (km)": round(route["distance_km"], 2),
                "Convoy time (min)": round(route["time_min"], 1),
                "Mean risk": round(route["mean_risk"], 3),
                "Max risk": round(route["max_risk"], 3),
                f"km above risk {config.HIGH_RISK}": round(route["high_risk_km"], 2),
                "Bridges/tunnels": route["bridges_tunnels"],
                "Note": route["same_as"] and f"same path as {route['same_as']}" or "",
            }
            for route in routes
        ]
    )

    def highlight_recommended(row):
        """Tint the recommended row so it stands out in the demo."""
        if "★" in str(row["Route"]):
            return ["background-color: rgba(22, 163, 74, 0.18)"] * len(row)
        return [""] * len(row)

    # Styler.format is needed as well as the rounding above: without it,
    # pandas prints every float at full precision (7.030000 rather than 7.03).
    number_format = {
        "Distance (km)": "{:.2f}",
        "Convoy time (min)": "{:.1f}",
        "Mean risk": "{:.3f}",
        "Max risk": "{:.3f}",
        f"km above risk {config.HIGH_RISK}": "{:.2f}",
        "Bridges/tunnels": "{:d}",
    }

    st.dataframe(
        table.style.format(number_format).apply(highlight_recommended, axis=1),
        hide_index=True,
        use_container_width=True,
    )

    # Colour key tying the table rows to the lines on the map.
    legend = " &nbsp;·&nbsp; ".join(
        f"<span style='color:{MODE_COLORS[m]};font-weight:700'>■ {m}</span>"
        for m in config.MODES
    )
    st.markdown(legend, unsafe_allow_html=True)

    st.success(f"**Recommended: {recommended}** — {reason}")
    st.markdown("**Why this route:** " + router.why_this_route(routes, recommended, ZONES))

else:
    st.info(
        "Set a start and an end point, then press **Find routes** in the sidebar."
    )


# ---------------------------------------------------------------------------
# About the model
# ---------------------------------------------------------------------------

with st.expander("About the AI model"):
    st.markdown(
        f"""
**Model:** `{METRICS['model']}` — a gradient boosting classifier from
scikit-learn, trained on **{METRICS['n_train']:,}** synthetic samples and
tested on **{METRICS['n_test']:,}** it never saw.

It predicts the probability of an incident on one road segment at one hour of
the day. That probability *is* the risk score, and the router turns it into
cost with `cost = length × (1 + α × risk)`, where α is 0 for Fastest,
{config.MODES['Balanced']:.0f} for Balanced and {config.MODES['Safest']:.0f}
for Safest.
"""
    )

    left, middle, right = st.columns(3)
    left.metric(
        "ROC AUC", f"{METRICS['roc_auc']:.3f}",
        delta=f"{METRICS['roc_auc'] - 0.5:+.3f} vs coin flip",
    )
    middle.metric(
        "Accuracy", f"{METRICS['accuracy']:.3f}",
        delta=f"{METRICS['accuracy'] - METRICS['baseline_accuracy']:+.3f} vs baseline",
    )
    right.metric(
        "Majority baseline", f"{METRICS['baseline_accuracy']:.3f}",
        help="Accuracy you would get by always predicting the more common class.",
    )

    st.markdown("**Which features matter** (drop in ROC AUC when a column is shuffled):")
    importance = (
        pd.Series(METRICS["feature_importance"], name="importance")
        .rename_axis("feature")
        .reset_index()
    )
    # Altair rather than st.bar_chart, because st.bar_chart puts the
    # categories in alphabetical order and this chart is only useful ranked.
    chart = (
        alt.Chart(importance)
        .mark_bar(color="#2563eb")
        .encode(
            x=alt.X("importance:Q", title="drop in ROC AUC"),
            y=alt.Y("feature:N", sort="-x", title=None),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")],
        )
        .properties(height=320)
    )
    st.altair_chart(chart, use_container_width=True)

    st.warning(
        "**Honest note on the data.** The training data is synthetic, generated "
        "by `synth_data.py`. Labels are drawn from a hidden formula — exposure "
        "to a threat zone, nearby past incidents, bridges and tunnels, narrow "
        "roads, night, and low road class — plus random noise. The model never "
        "sees that formula, so a high ROC AUC shows it recovered a planted "
        "pattern from noisy examples. It is **not** evidence that the model "
        "would predict real-world risk; that would need real incident data."
    )

st.caption(
    "Roads: © OpenStreetMap contributors. Threat data: synthetic, generated "
    "locally, fictional. Built for a college project demonstration."
)
