"""Small geo helpers shared across AIS cleaning and interpolation.

AIS lat/lon are in degrees; everything downstream (speed outlier filtering,
interpolation uncertainty) needs real distances, so we convert via the
haversine formula rather than treating degree differences as distances.
"""

from __future__ import annotations

import math

EARTH_RADIUS_M = 6_371_000.0


def offset_latlon(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    """Moves (lat, lon) by (north_m, east_m) metres, via a local equirectangular
    approximation — fine for the small (sub-scene / per-AIS-interval) distances
    this project uses it for; not valid for long-range navigation."""
    new_lat = lat + math.degrees(north_m / EARTH_RADIUS_M)
    new_lon = lon + math.degrees(east_m / (EARTH_RADIUS_M * math.cos(math.radians(new_lat))))
    return new_lat, new_lon


def velocity_vector_mps(
    lat1: float, lon1: float, lat2: float, lon2: float, dt_s: float
) -> tuple[float, float]:
    """(north_mps, east_mps) implied by moving from (lat1,lon1) to (lat2,lon2)
    over dt_s seconds. Same small-distance approximation as `offset_latlon`."""
    if dt_s <= 0:
        return 0.0, 0.0
    avg_lat_rad = math.radians((lat1 + lat2) / 2)
    north_m = math.radians(lat2 - lat1) * EARTH_RADIUS_M
    east_m = math.radians(lon2 - lon1) * EARTH_RADIUS_M * math.cos(avg_lat_rad)
    return north_m / dt_s, east_m / dt_s


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return EARTH_RADIUS_M * c
