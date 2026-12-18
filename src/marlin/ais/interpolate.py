"""Position interpolation/extrapolation at an arbitrary query time (e.g. to
align an AIS track with a SAR scene's acquisition time).

Per CLAUDE.md: an interpolated point is never presented as ground truth —
every result carries `method` and `uncertainty_m`. Both heuristics here are
deliberately simple and documented as such; they are not formal error bounds.
"""

from __future__ import annotations

import pandas as pd

from marlin.ais.geo import haversine_distance_m, offset_latlon, velocity_vector_mps
from marlin.ais.schemas import InterpolatedPosition, InterpolationMethod

DEFAULT_EXACT_TOLERANCE_S = 1.0
# Used only when extrapolating from a track with a single point (no velocity
# to infer): an assumed worst-case speed, ~19 knots, so uncertainty still
# grows with how far outside the track's time range the query is.
DEFAULT_ASSUMED_SPEED_MPS = 10.0


def _implied_speed_mps(p0: pd.Series, p1: pd.Series) -> float:
    dt = (p1["timestamp"] - p0["timestamp"]).total_seconds()
    if dt <= 0:
        return 0.0
    distance = haversine_distance_m(p0["lat"], p0["lon"], p1["lat"], p1["lon"])
    return distance / dt


def _interpolate_linear(track: pd.DataFrame, query_time: pd.Timestamp) -> InterpolatedPosition:
    times = track["timestamp"]
    i1 = int(times.searchsorted(query_time))
    i0 = i1 - 1
    p0, p1 = track.iloc[i0], track.iloc[i1]

    gap = (p1["timestamp"] - p0["timestamp"]).total_seconds()
    frac = (query_time - p0["timestamp"]).total_seconds() / gap
    lat = p0["lat"] + frac * (p1["lat"] - p0["lat"])
    lon = p0["lon"] + frac * (p1["lon"] - p0["lon"])

    # Heuristic uncertainty: 0 at either endpoint (we're at an observed
    # point), peaking at half the interval's traveled distance at the
    # midpoint (a vessel could have deviated from the straight line we
    # assumed by roughly that much before returning to its next known fix).
    speed = _implied_speed_mps(p0, p1)
    parabola = 4 * frac * (1 - frac)
    uncertainty_m = 0.5 * speed * gap * parabola

    return InterpolatedPosition(
        mmsi=str(p0["mmsi"]),
        timestamp=query_time,
        lat=lat,
        lon=lon,
        method=InterpolationMethod.LINEAR,
        uncertainty_m=uncertainty_m,
    )


def _extrapolate(track: pd.DataFrame, query_time: pd.Timestamp) -> InterpolatedPosition:
    times = track["timestamp"]
    before_start = query_time < times.iloc[0]

    if len(track) >= 2:
        if before_start:
            p0, p1 = track.iloc[0], track.iloc[1]
        else:
            p0, p1 = track.iloc[-2], track.iloc[-1]
        anchor = p0 if before_start else p1
        dt_s = (p1["timestamp"] - p0["timestamp"]).total_seconds()
        north_mps, east_mps = velocity_vector_mps(p0["lat"], p0["lon"], p1["lat"], p1["lon"], dt_s)
        speed = _implied_speed_mps(p0, p1)
    else:
        anchor = track.iloc[0]
        north_mps = east_mps = 0.0
        speed = DEFAULT_ASSUMED_SPEED_MPS

    dt = (query_time - anchor["timestamp"]).total_seconds()
    lat, lon = offset_latlon(anchor["lat"], anchor["lon"], north_mps * dt, east_mps * dt)
    uncertainty_m = speed * abs(dt)

    return InterpolatedPosition(
        mmsi=str(anchor["mmsi"]),
        timestamp=query_time,
        lat=lat,
        lon=lon,
        method=InterpolationMethod.EXTRAPOLATION,
        uncertainty_m=uncertainty_m,
    )


def interpolate_position(
    track: pd.DataFrame,
    query_time: pd.Timestamp,
    exact_tolerance_s: float = DEFAULT_EXACT_TOLERANCE_S,
) -> InterpolatedPosition:
    """Returns the track's position at `query_time`: exact if a message is
    within `exact_tolerance_s`, else linear interpolation between the two
    bracketing messages, else extrapolation beyond the track's time range.
    `track` must be time-sorted (see `marlin.ais.tracks.build_tracks`)."""
    if track.empty:
        raise ValueError("cannot interpolate position from an empty track")

    query_time = pd.Timestamp(query_time)
    times = track["timestamp"]
    deltas = (times - query_time).abs()
    nearest_idx = deltas.idxmin()

    if deltas.loc[nearest_idx].total_seconds() <= exact_tolerance_s:
        row = track.loc[nearest_idx]
        return InterpolatedPosition(
            mmsi=str(row["mmsi"]),
            timestamp=query_time,
            lat=row["lat"],
            lon=row["lon"],
            method=InterpolationMethod.EXACT,
            uncertainty_m=0.0,
        )

    if query_time < times.iloc[0] or query_time > times.iloc[-1]:
        return _extrapolate(track, query_time)
    return _interpolate_linear(track, query_time)
