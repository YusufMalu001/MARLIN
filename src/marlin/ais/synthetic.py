"""Synthetic AIS track generator: a straight-line, constant-speed vessel
track with optional position noise, dropped messages (gaps, for testing
interpolation/extrapolation), and injected outlier jumps (for testing the
speed-outlier filter) — so marlin.ais can be built and tested without a real
AIS feed or a Marine-Cadastre-style download.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from marlin.ais.geo import EARTH_RADIUS_M

KNOTS_PER_MPS = 1.943_844


def _offset_latlon(lat: float, lon: float, north_m: float, east_m: float) -> tuple[float, float]:
    new_lat = lat + math.degrees(north_m / EARTH_RADIUS_M)
    new_lon = lon + math.degrees(east_m / (EARTH_RADIUS_M * math.cos(math.radians(new_lat))))
    return new_lat, new_lon


def generate_synthetic_track(
    mmsi: str,
    start_time: datetime,
    n_points: int = 20,
    interval_s: float = 60.0,
    start_lat: float = 10.0,
    start_lon: float = 100.0,
    speed_mps: float = 5.0,
    heading_deg: float = 45.0,
    seed: int = 0,
    position_noise_m: float = 0.0,
    drop_indices: set[int] | None = None,
    outlier_indices: set[int] | None = None,
    outlier_jump_m: float = 50_000.0,
) -> pd.DataFrame:
    """Generates `n_points` AIS messages at `interval_s` spacing along a
    straight line at constant speed/heading. `drop_indices` removes those
    points from the output (simulating missing broadcasts); `outlier_indices`
    displaces those points by `outlier_jump_m` (simulating a bad fix)."""
    rng = np.random.default_rng(seed)
    drop_indices = drop_indices or set()
    outlier_indices = outlier_indices or set()
    heading_rad = math.radians(heading_deg)

    lat, lon = start_lat, start_lon
    records = []
    for i in range(n_points):
        if i > 0:
            north_m = speed_mps * interval_s * math.cos(heading_rad)
            east_m = speed_mps * interval_s * math.sin(heading_rad)
            lat, lon = _offset_latlon(lat, lon, north_m, east_m)

        point_lat, point_lon = lat, lon
        if position_noise_m > 0:
            point_lat, point_lon = _offset_latlon(
                point_lat,
                point_lon,
                rng.normal(0.0, position_noise_m),
                rng.normal(0.0, position_noise_m),
            )
        if i in outlier_indices:
            point_lat, point_lon = _offset_latlon(point_lat, point_lon, outlier_jump_m, 0.0)
        if i in drop_indices:
            continue

        records.append(
            {
                "mmsi": mmsi,
                "timestamp": start_time + timedelta(seconds=i * interval_s),
                "lat": point_lat,
                "lon": point_lon,
                "sog_knots": speed_mps * KNOTS_PER_MPS,
                "cog_deg": heading_deg % 360.0,
                "heading_deg": heading_deg % 360.0,
                "nav_status": "under way using engine",
                "source": "synthetic",
            }
        )
    return pd.DataFrame.from_records(records)
