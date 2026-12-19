"""Pure trajectory-feature functions over one AIS track (a time-sorted
DataFrame as `marlin.ais.tracks.build_tracks()` returns, with
`timestamp, lat, lon` columns at minimum). No class-level statistics or
detector logic lives here - that is each anomaly category's own job; these
stay simple, single-track, and independently testable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from marlin.ais.geo import haversine_distance_m, offset_latlon, velocity_vector_mps


def speed_series_mps(track: pd.DataFrame) -> np.ndarray:
    """Implied speed (m/s) between each consecutive pair of fixes - one
    shorter than the number of points. Empty for a track with <2 points."""
    if len(track) < 2:
        return np.array([])
    speeds = []
    for i in range(1, len(track)):
        dt_s = (track["timestamp"].iloc[i] - track["timestamp"].iloc[i - 1]).total_seconds()
        if dt_s <= 0:
            speeds.append(0.0)
            continue
        distance_m = haversine_distance_m(
            track["lat"].iloc[i - 1], track["lon"].iloc[i - 1],
            track["lat"].iloc[i], track["lon"].iloc[i],
        )
        speeds.append(distance_m / dt_s)
    return np.array(speeds)


def dwell_time_s_within_radius(track: pd.DataFrame, radius_m: float) -> float:
    """Total elapsed time (seconds) the track spends within `radius_m` of its
    own centroid - a track that never leaves a small area has a dwell time
    close to its whole duration; one that transits through has close to 0."""
    if len(track) < 2:
        return 0.0
    centroid_lat = track["lat"].mean()
    centroid_lon = track["lon"].mean()
    distances = np.array(
        [
            haversine_distance_m(centroid_lat, centroid_lon, lat, lon)
            for lat, lon in zip(track["lat"], track["lon"], strict=True)
        ]
    )
    within = distances <= radius_m

    dwell_s = 0.0
    for i in range(1, len(track)):
        if within[i - 1] and within[i]:
            dwell_s += (track["timestamp"].iloc[i] - track["timestamp"].iloc[i - 1]).total_seconds()
    return dwell_s


def low_speed_fraction(track: pd.DataFrame, speed_threshold_mps: float) -> float:
    """Fraction of consecutive-fix intervals below `speed_threshold_mps`.
    `0.0` for a track with fewer than 2 points (nothing to measure)."""
    speeds = speed_series_mps(track)
    if len(speeds) == 0:
        return 0.0
    return float((speeds < speed_threshold_mps).mean())


def reporting_gaps_s(track: pd.DataFrame) -> np.ndarray:
    """Seconds between each consecutive pair of fixes - the track's own
    reporting-interval samples, gaps included."""
    if len(track) < 2:
        return np.array([])
    timestamps = track["timestamp"].to_numpy()
    return np.array(
        [
            (timestamps[i] - timestamps[i - 1]) / np.timedelta64(1, "s")
            for i in range(1, len(timestamps))
        ]
    )


def dead_reckoning_errors_m(track: pd.DataFrame) -> np.ndarray:
    """One-step-ahead constant-velocity prediction error (metres): for each
    triple of consecutive fixes, predicts the third from the first two's
    implied velocity and compares to the actual third. One shorter than
    `reporting_gaps_s` (needs 3 points per error, not 2); empty for <3
    points."""
    if len(track) < 3:
        return np.array([])
    errors = []
    for i in range(2, len(track)):
        lat0, lon0 = track["lat"].iloc[i - 2], track["lon"].iloc[i - 2]
        lat1, lon1 = track["lat"].iloc[i - 1], track["lon"].iloc[i - 1]
        lat2, lon2 = track["lat"].iloc[i], track["lon"].iloc[i]
        dt01 = (track["timestamp"].iloc[i - 1] - track["timestamp"].iloc[i - 2]).total_seconds()
        dt12 = (track["timestamp"].iloc[i] - track["timestamp"].iloc[i - 1]).total_seconds()
        if dt01 <= 0 or dt12 <= 0:
            errors.append(0.0)
            continue
        north_mps, east_mps = velocity_vector_mps(lat0, lon0, lat1, lon1, dt01)
        predicted_lat, predicted_lon = offset_latlon(
            lat1, lon1, north_mps * dt12, east_mps * dt12
        )
        errors.append(haversine_distance_m(predicted_lat, predicted_lon, lat2, lon2))
    return np.array(errors)
