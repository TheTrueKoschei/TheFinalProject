"""
Synthetic threat data generator.

IMPORTANT: every number produced by this module is FICTIONAL. Nothing here is
derived from, or intended to represent, any real military position, unit,
incident or intelligence product. It exists so that the risk model has
something to learn from, and the whole user interface labels it as synthetic.

Three things are generated, all seeded from config.SEED so that repeated runs
give identical data:

  1. threat zones  - circular areas of elevated risk, plus no-go zones
  2. incidents     - fictional past incident points, clustered on the zones
  3. training rows - (edge, hour) samples labelled by a hidden rule

The hidden rule in make_training_samples is the "ground truth" the machine
learning model has to rediscover. The model never sees the rule itself, only
the noisy 0/1 labels it produces.
"""

import json

import numpy as np

import config
import geo

THREAT_TYPES = [
    "reported hostile activity",
    "ambush-prone stretch",
    "unrest area",
]


def _rng():
    """A fresh random generator with the project seed, for reproducibility."""
    return np.random.default_rng(config.SEED)


# ---------------------------------------------------------------------------
# 1. Threat zones and no-go zones
# ---------------------------------------------------------------------------

def make_threat_zones(G):
    """
    Create circular threat zones and no-go zones centred on random junctions.

    Zones are centred on real graph nodes so that they always land on the road
    network rather than in the middle of a field, which makes the demo show
    visible detours.

    Returns a dict with two lists, "threats" and "no_go". Each zone is a plain
    dict so that it serialises straight to GeoJSON.
    """
    rng = _rng()
    nodes = list(G.nodes)

    # Draw all the centres at once, without repeats, so two zones never
    # sit exactly on top of each other.
    n_total = config.N_THREAT_ZONES + config.N_NO_GO_ZONES
    chosen = rng.choice(len(nodes), size=n_total, replace=False)

    threats = []
    for i in range(config.N_THREAT_ZONES):
        node = nodes[chosen[i]]
        threats.append(
            {
                "id": f"TZ-{i + 1:02d}",
                "lat": float(G.nodes[node]["y"]),
                "lon": float(G.nodes[node]["x"]),
                "radius_m": float(rng.uniform(*config.THREAT_RADIUS_M)),
                "intensity": float(rng.uniform(*config.THREAT_INTENSITY)),
                "threat_type": THREAT_TYPES[i % len(THREAT_TYPES)],
                "synthetic": True,
            }
        )

    no_go = []
    for j in range(config.N_NO_GO_ZONES):
        node = nodes[chosen[config.N_THREAT_ZONES + j]]
        no_go.append(
            {
                "id": f"NG-{j + 1:02d}",
                "lat": float(G.nodes[node]["y"]),
                "lon": float(G.nodes[node]["x"]),
                "radius_m": float(rng.uniform(*config.NO_GO_RADIUS_M)),
                "intensity": 1.0,
                "threat_type": "no-go area (closed to convoy traffic)",
                "synthetic": True,
            }
        )

    return {"threats": threats, "no_go": no_go}


def _zone_to_feature(zone, kind):
    """Turn one zone dict into a GeoJSON point feature carrying its radius."""
    return {
        "type": "Feature",
        "geometry": {
            # GeoJSON order is (longitude, latitude) - the opposite of folium.
            "type": "Point",
            "coordinates": [zone["lon"], zone["lat"]],
        },
        "properties": {
            "id": zone["id"],
            "kind": kind,
            "radius_m": zone["radius_m"],
            "intensity": zone["intensity"],
            "threat_type": zone["threat_type"],
            "synthetic": True,
            "disclaimer": "SYNTHETIC DATA - not a real threat assessment",
        },
    }


def save_zones(zones, path=None):
    """Write the zones to cache/threats.geojson, flagged as synthetic."""
    path = path or (config.CACHE_DIR / config.THREATS_FILE)
    features = [_zone_to_feature(z, "threat") for z in zones["threats"]]
    features += [_zone_to_feature(z, "no_go") for z in zones["no_go"]]
    payload = {
        "type": "FeatureCollection",
        "synthetic": True,
        "disclaimer": "All threat data in this file is randomly generated and fictional.",
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_zones(path=None):
    """Read cache/threats.geojson back into the dict form used in code."""
    path = path or (config.CACHE_DIR / config.THREATS_FILE)
    data = json.loads(path.read_text())
    zones = {"threats": [], "no_go": []}
    for feature in data["features"]:
        lon, lat = feature["geometry"]["coordinates"]
        props = feature["properties"]
        zone = {
            "id": props["id"],
            "lat": lat,
            "lon": lon,
            "radius_m": props["radius_m"],
            "intensity": props["intensity"],
            "threat_type": props["threat_type"],
            "synthetic": True,
        }
        zones["no_go" if props["kind"] == "no_go" else "threats"].append(zone)
    return zones


# ---------------------------------------------------------------------------
# 2. Fictional past incidents
# ---------------------------------------------------------------------------

def make_incidents(zones):
    """
    Generate fictional past incident points with an hour of day each.

    70% are scattered around the threat zones using a normal distribution with
    sigma equal to the zone radius, which is what gives the model a learnable
    link between "near a zone" and "incidents nearby". The remaining 30% are
    spread uniformly over the region as background noise, so the model cannot
    simply memorise the zones.

    Returns a dict of NumPy arrays: lat, lon, hour, is_night.
    """
    rng = np.random.default_rng(config.SEED + 1)
    threats = zones["threats"]

    n_clustered = int(config.N_INCIDENTS * config.INCIDENT_CLUSTER_FRACTION)
    n_scattered = config.N_INCIDENTS - n_clustered

    # --- clustered around threat zones -------------------------------------
    # Work in local metres, then convert back, so that "sigma = radius" means
    # the same thing in every direction.
    zone_pick = rng.integers(0, len(threats), size=n_clustered)
    centre_lat = np.array([threats[i]["lat"] for i in zone_pick])
    centre_lon = np.array([threats[i]["lon"] for i in zone_pick])
    sigma = np.array([threats[i]["radius_m"] for i in zone_pick])

    cx, cy = geo.to_local_m(centre_lat, centre_lon)
    cx = cx + rng.normal(0.0, sigma)
    cy = cy + rng.normal(0.0, sigma)
    clustered_lat, clustered_lon = geo.to_latlon(cx, cy)

    # --- scattered uniformly over the square region ------------------------
    r = config.RADIUS_M
    sx = rng.uniform(-r, r, size=n_scattered)
    sy = rng.uniform(-r, r, size=n_scattered)
    scattered_lat, scattered_lon = geo.to_latlon(sx, sy)

    lat = np.concatenate([clustered_lat, scattered_lat])
    lon = np.concatenate([clustered_lon, scattered_lon])

    # --- hour of day, weighted towards night -------------------------------
    night_hours = np.array([19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6])
    day_hours = np.array([7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18])
    pick_night = rng.random(config.N_INCIDENTS) < config.NIGHT_INCIDENT_FRACTION
    hour = np.where(
        pick_night,
        rng.choice(night_hours, size=config.N_INCIDENTS),
        rng.choice(day_hours, size=config.N_INCIDENTS),
    )

    return {
        "lat": lat,
        "lon": lon,
        "hour": hour,
        "is_night": geo.is_night_hour(hour).astype(int),
    }


def save_incidents(incidents, path=None):
    """Write the incidents to cache/incidents.geojson, flagged as synthetic."""
    path = path or (config.CACHE_DIR / config.INCIDENTS_FILE)
    features = []
    for i in range(len(incidents["lat"])):
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [
                        float(incidents["lon"][i]),
                        float(incidents["lat"][i]),
                    ],
                },
                "properties": {
                    "hour": int(incidents["hour"][i]),
                    "is_night": int(incidents["is_night"][i]),
                    "synthetic": True,
                },
            }
        )
    payload = {
        "type": "FeatureCollection",
        "synthetic": True,
        "disclaimer": "All incidents in this file are randomly generated and fictional.",
        "features": features,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path


# ---------------------------------------------------------------------------
# 3. Training samples
# ---------------------------------------------------------------------------

# The columns the model is trained on, in a fixed order. Everything that
# touches the model (training, scoring, feature importances) uses this list,
# so the order can never drift between training and prediction.
MODEL_FEATURES = [
    "zone_exposure",
    "incidents_500m",
    "is_bridge_or_tunnel",
    "is_narrow",
    "is_night",
    "low_class",
    "road_class",
    "lanes",
    "length_m",
    "dist_to_threat_m",
]


def _sigmoid(z):
    """Standard logistic function, mapping any number to a probability."""
    return 1.0 / (1.0 + np.exp(-z))


def hidden_risk_probability(df, is_night):
    """
    The hidden rule that labels the training data.

    This is the "ground truth" of the simulation: a weighted sum of a few
    features, squashed through a sigmoid to give a probability of an incident.
    The model is never shown this formula, only samples labelled by it, so a
    high ROC AUC means the model genuinely recovered the pattern.

    `df` is a feature table and `is_night` a 0/1 array of the same length.
    """
    z = (
        -3.0
        + 2.5 * df["zone_exposure"].to_numpy()
        + 0.8 * np.minimum(df["incidents_500m"].to_numpy() / 5.0, 1.0)
        + 0.7 * df["is_bridge_or_tunnel"].to_numpy()
        + 0.5 * df["is_narrow"].to_numpy()
        + 0.6 * np.asarray(is_night)
        + 0.4 * df["low_class"].to_numpy()
    )
    return _sigmoid(z)


def make_training_samples(features_df):
    """
    Build the training table: random (edge, hour) pairs with noisy labels.

    Each row is one road segment considered at one hour of the day. The label
    is drawn at random with the probability given by the hidden rule, so the
    data is genuinely noisy: the same edge at the same hour can be labelled 0
    once and 1 another time. That is what stops the model from simply
    memorising the answer, and it is why the AUC lands well short of 1.0.

    Returns a DataFrame with MODEL_FEATURES plus a "label" column.
    """
    rng = np.random.default_rng(config.SEED + 2)
    n = config.N_TRAINING_SAMPLES

    # Pick random edges, with replacement: there are usually fewer edges than
    # the 30,000 samples we want, and each edge appears at several hours.
    rows = rng.integers(0, len(features_df), size=n)
    samples = features_df.iloc[rows].reset_index(drop=True).copy()

    hour = rng.integers(0, 24, size=n)
    samples["hour"] = hour
    samples["is_night"] = geo.is_night_hour(hour).astype(int)

    p = hidden_risk_probability(samples, samples["is_night"].to_numpy())
    samples["label"] = (rng.random(n) < p).astype(int)

    return samples
