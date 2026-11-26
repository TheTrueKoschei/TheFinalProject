"""
Small geometry helpers shared by the feature and app code.

Over an 8 km region we can treat the Earth as flat: we project latitude and
longitude onto local metres with an equirectangular projection centred on
config.CENTER. The error at this scale is a few metres, which is far smaller
than the uncertainty in the data itself, and it lets us use fast NumPy array
arithmetic instead of calling a geodesic function per edge.
"""

import numpy as np

import config

# Metres per degree of latitude (very nearly constant).
M_PER_DEG_LAT = 111_320.0


def _m_per_deg_lon(lat_deg):
    """Metres per degree of longitude shrinks as you move away from the equator."""
    return 111_320.0 * np.cos(np.radians(lat_deg))


def to_local_m(lat, lon):
    """
    Convert latitude/longitude (degrees) to local (x_east, y_north) metres.

    Accepts scalars or NumPy arrays. The origin is config.CENTER.
    """
    lat0, lon0 = config.CENTER
    x = (np.asarray(lon, dtype=float) - lon0) * _m_per_deg_lon(lat0)
    y = (np.asarray(lat, dtype=float) - lat0) * M_PER_DEG_LAT
    return x, y


def to_latlon(x, y):
    """Inverse of to_local_m: local metres back to (lat, lon) degrees."""
    lat0, lon0 = config.CENTER
    lat = np.asarray(y, dtype=float) / M_PER_DEG_LAT + lat0
    lon = np.asarray(x, dtype=float) / _m_per_deg_lon(lat0) + lon0
    return lat, lon


def haversine_m(lat1, lon1, lat2, lon2):
    """
    Great-circle distance in metres between two points.

    Used as the A* heuristic, where a slight under-estimate is required for
    the search to stay correct.
    """
    r = 6_371_000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(a))


def is_night_hour(hour):
    """
    True when `hour` (0-23) counts as night.

    Night runs from NIGHT_START_HOUR in the evening through to NIGHT_END_HOUR
    the next morning, so the test wraps around midnight.
    """
    hour = np.asarray(hour)
    return (hour >= config.NIGHT_START_HOUR) | (hour <= config.NIGHT_END_HOUR)
