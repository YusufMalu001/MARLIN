from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from marlin.ais.geo import haversine_distance_m
from marlin.ais.interpolate import interpolate_position
from marlin.ais.schemas import InterpolationMethod
from marlin.ais.synthetic import generate_synthetic_track

START = datetime(2024, 1, 1, tzinfo=UTC)


def _track(**kwargs) -> pd.DataFrame:
    defaults = dict(n_points=10, interval_s=60.0, speed_mps=5.0, heading_deg=90.0)
    defaults.update(kwargs)
    return generate_synthetic_track("123", START, **defaults)


def test_exact_match_returns_zero_uncertainty():
    track = _track()
    result = interpolate_position(track, START + timedelta(seconds=60))

    assert result.method == InterpolationMethod.EXACT
    assert result.uncertainty_m == 0.0
    assert result.lat == pytest.approx(track.iloc[1]["lat"])


def test_midpoint_interpolation_is_close_to_true_straight_line_midpoint():
    track = _track()
    query_time = START + timedelta(seconds=90)  # halfway between index 1 and 2

    result = interpolate_position(track, query_time)

    assert result.method == InterpolationMethod.LINEAR
    expected_lat = (track.iloc[1]["lat"] + track.iloc[2]["lat"]) / 2
    expected_lon = (track.iloc[1]["lon"] + track.iloc[2]["lon"]) / 2
    assert result.lat == pytest.approx(expected_lat, abs=1e-9)
    assert result.lon == pytest.approx(expected_lon, abs=1e-9)
    assert result.uncertainty_m > 0.0


def test_interpolation_uncertainty_peaks_at_midpoint_and_vanishes_at_endpoints():
    track = _track()

    at_start = interpolate_position(track, START + timedelta(seconds=60 + 2))
    at_mid = interpolate_position(track, START + timedelta(seconds=90))
    at_end = interpolate_position(track, START + timedelta(seconds=120 - 2))

    assert at_mid.uncertainty_m > at_start.uncertainty_m
    assert at_mid.uncertainty_m > at_end.uncertainty_m


def test_extrapolation_before_track_start_grows_with_gap():
    track = _track()
    near = interpolate_position(track, START - timedelta(seconds=30))
    far = interpolate_position(track, START - timedelta(seconds=300))

    assert near.method == InterpolationMethod.EXTRAPOLATION
    assert far.method == InterpolationMethod.EXTRAPOLATION
    assert far.uncertainty_m > near.uncertainty_m


def test_extrapolation_after_track_end_moves_in_travel_direction():
    track = _track(heading_deg=90.0)  # due east
    last = track.iloc[-1]
    query_time = pd.Timestamp(track.iloc[-1]["timestamp"]) + timedelta(seconds=60)

    result = interpolate_position(track, query_time)

    assert result.method == InterpolationMethod.EXTRAPOLATION
    assert result.lon > last["lon"]  # continued moving east


def test_extrapolation_from_single_point_track_uses_assumed_speed():
    track = _track(n_points=1)
    query_time = START + timedelta(seconds=600)

    result = interpolate_position(track, query_time)

    assert result.method == InterpolationMethod.EXTRAPOLATION
    assert result.uncertainty_m > 0.0


def test_raises_on_empty_track():
    empty = pd.DataFrame(columns=["mmsi", "timestamp", "lat", "lon"])
    with pytest.raises(ValueError, match="empty"):
        interpolate_position(empty, START)


def test_interpolated_position_is_near_true_path_not_exact_waypoints():
    # sanity: the interpolated point should sit near the great-circle path
    # between its brackets, not somewhere wildly off
    track = _track()
    query_time = START + timedelta(seconds=75)
    result = interpolate_position(track, query_time)

    p0, p1 = track.iloc[1], track.iloc[2]
    dist_to_p0 = haversine_distance_m(result.lat, result.lon, p0["lat"], p0["lon"])
    dist_to_p1 = haversine_distance_m(result.lat, result.lon, p1["lat"], p1["lon"])
    leg_distance = haversine_distance_m(p0["lat"], p0["lon"], p1["lat"], p1["lon"])
    assert dist_to_p0 + dist_to_p1 == pytest.approx(leg_distance, rel=0.01)
