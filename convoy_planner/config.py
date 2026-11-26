"""
Central configuration for the AI Convoy Route Planner.

Everything that a demonstrator might reasonably want to change lives here:
the map region, how fast a convoy travels, and how strongly each route mode
cares about risk. No other module hard-codes these numbers.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Region of interest
# ---------------------------------------------------------------------------

# Centre of the demo region: Dehradun, Uttarakhand (latitude, longitude).
# Change this pair to move the whole application to another town.
CENTER = (30.3165, 78.0322)

# Radius in metres around CENTER for which road data is downloaded.
# Smaller = faster download. 8 km gives a city-sized network.
RADIUS_M = 8000

# OSMnx network type. "drive" keeps only roads a vehicle can legally use.
NETWORK_TYPE = "drive"

# Overpass is the OpenStreetMap query service OSMnx downloads roads from.
# Leave this as None to use OSMnx's default (https://overpass-api.de/api).
# If that endpoint is slow, rate-limited or blocked on your network, set the
# environment variable CONVOY_OVERPASS_URL to a public mirror, for example:
#     set CONVOY_OVERPASS_URL=https://overpass.private.coffee/api
# Only the road download uses this; nothing else needs the internet.
OVERPASS_URL = os.environ.get("CONVOY_OVERPASS_URL") or None

# One seed for every random choice in the project, so each run of
# build_all.py reproduces exactly the same synthetic data and model.
SEED = 42

# All generated artifacts (road graph, model, metrics, threats) live here.
# This directory is git-ignored: it is rebuilt by build_all.py.
CACHE_DIR = Path(__file__).parent / "cache"

# ---------------------------------------------------------------------------
# Convoy movement model
# ---------------------------------------------------------------------------

# Assumed convoy speed in km/h for each OpenStreetMap "highway" class.
# A military convoy is slower than ordinary traffic: it is long, heavy and
# travels at the pace of its slowest vehicle, so these are well below the
# posted limits.
CONVOY_SPEED_KMH = {
    "motorway": 50,
    "motorway_link": 50,
    "trunk": 50,
    "trunk_link": 50,
    "primary": 40,
    "primary_link": 40,
    "secondary": 35,
    "secondary_link": 35,
    "tertiary": 30,
    "tertiary_link": 30,
    "residential": 20,
    "unclassified": 20,
    "living_street": 20,
}

# Speed used for any highway tag not listed above (service roads, tracks...).
DEFAULT_SPEED_KMH = 25

# ---------------------------------------------------------------------------
# Route modes
# ---------------------------------------------------------------------------

# Each mode is a value of alpha in the edge cost formula
#     cost = length_m * (1 + alpha * risk)
# alpha = 0   -> risk is ignored, the route is the shortest/fastest one.
# alpha = 15  -> a maximum-risk road is treated as 16x longer than it is,
#                so the router will take long detours to avoid it.
MODES = {
    "Fastest": 0.0,
    "Balanced": 3.0,
    "Safest": 15.0,
}

# A stretch of road counts as "high risk" in the route statistics when its
# predicted risk is above this threshold.
#
# Worth knowing for the demo: with the default region and synthetic data, the
# model's daytime predictions only just reach 0.6 (about 0.1% of roads), while
# at night roughly 1.5% of roads pass it. So "km in high risk" is mainly a
# night-time measure - which is realistic, but it means a daytime demo should
# point at the mean-risk column instead. Lower this to about 0.45 if you want
# the high-risk column to be busy during the day too.
HIGH_RISK = 0.6

# The recommended route is the Safest one, unless it takes more than this
# fraction longer than the Fastest route; then Balanced is recommended.
MAX_SAFEST_TIME_PENALTY = 0.40

# ---------------------------------------------------------------------------
# Synthetic threat data (all fictional - see synth_data.py)
# ---------------------------------------------------------------------------

N_THREAT_ZONES = 6          # circular areas of elevated risk
THREAT_RADIUS_M = (400, 1200)
THREAT_INTENSITY = (0.3, 1.0)

N_NO_GO_ZONES = 2           # areas routes must never enter
NO_GO_RADIUS_M = (300, 600)

N_INCIDENTS = 400           # fictional past incident points
INCIDENT_CLUSTER_FRACTION = 0.70   # share drawn around threat zones
NIGHT_INCIDENT_FRACTION = 0.60     # share occurring between 19:00 and 06:00

N_TRAINING_SAMPLES = 30000  # rows of (edge, hour) used to train the model

# Radius in metres used for the "incidents nearby" feature.
INCIDENT_RADIUS_M = 500

# Hours counted as night, used for the is_night feature.
NIGHT_START_HOUR = 19   # 19:00 inclusive
NIGHT_END_HOUR = 6      # 06:00 inclusive

# Risk heat layer: the region has ~60,000 road segments, and drawing them all
# produces tens of megabytes of map and takes many seconds, which would stall a
# live demo. So the layer shows only the riskiest roads: those at or above
# HEAT_MIN_RISK, capped at HEAT_MAX_SEGMENTS. Those are the ones worth looking
# at anyway - the low-risk majority is simply the background.
HEAT_MIN_RISK = 0.25
HEAT_MAX_SEGMENTS = 6000

# Representative hours used when scoring the whole graph for day and night.
DAY_HOUR = 12
NIGHT_HOUR = 22

# ---------------------------------------------------------------------------
# Preset demo points (fallback for the demo if map clicking misbehaves)
# ---------------------------------------------------------------------------

# Named (latitude, longitude) points inside the region. These are ordinary
# public landmarks used only as map locations.
PRESET_POINTS = {
    "Clock Tower (city centre)": (30.3255, 78.0436),
    "ISBT Dehradun (bus terminal)": (30.2868, 77.9980),
    "Rajpur Road (north)": (30.3651, 78.0727),
    "Dehradun Railway Station": (30.3140, 78.0320),
    "Prem Nagar (west)": (30.3307, 77.9437),
}

# Cached file names, so every module agrees on them.
GRAPH_FILE = "graph.graphml"
SCORED_GRAPH_FILE = "graph_scored.pkl"
THREATS_FILE = "threats.geojson"
INCIDENTS_FILE = "incidents.geojson"
MODEL_FILE = "model.joblib"
METRICS_FILE = "metrics.json"
