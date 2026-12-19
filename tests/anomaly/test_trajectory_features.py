from datetime import datetime, timedelta

import pandas as pd
import pytest

from marlin.anomaly.trajectory_features import (
    dead_reckoning_errors_m,
    dwell_time_s_within_radius,
    low_speed_fraction,
    reporting_gaps_s,
    speed_series_mps,
)

T0 = datetime(2024, 1, 1, 0, 0, 0)


def _track(fixes: list[tuple[float, float, int]]) -> pd.DataFrame:
    """fixes: list of (lat, lon, seconds_since_T0)."""
    return pd.DataFrame(
        {
            "lat": [f[0] for f in fixes],
            "lon": [f[1] for f in fixes],
            "timestamp": [T0 + timedelta(seconds=f[2]) for f in fixes],
        }
    )


def test_speed_series_mps_empty_for_single_point():
    assert speed_series_mps(_track([(0.0, 0.0, 0)])).size == 0


def test_speed_series_mps_constant_velocity_track():
    # ~0.009 deg latitude ~= 1000m; 100s -> ~10 m/s
    track = _track([(0.0, 0.0, 0), (0.009, 0.0, 100), (0.018, 0.0, 200)])
    speeds = speed_series_mps(track)
    assert speeds.shape == (2,)
    assert speeds[0] == pytest.approx(10.0, rel=0.02)
    assert speeds[1] == pytest.approx(10.0, rel=0.02)


def test_dwell_time_within_radius_for_stationary_track():
    # All fixes within a tiny jitter of one spot across 1000s.
    track = _track([(0.0, 0.0, 0), (0.0001, 0.0, 500), (0.0, 0.0001, 1000)])
    dwell = dwell_time_s_within_radius(track, radius_m=100.0)
    assert dwell == pytest.approx(1000.0)


def test_dwell_time_within_radius_for_transiting_track():
    track = _track([(0.0, 0.0, 0), (0.1, 0.0, 500), (0.2, 0.0, 1000)])
    dwell = dwell_time_s_within_radius(track, radius_m=100.0)
    assert dwell < 1000.0


def test_low_speed_fraction_all_slow():
    track = _track([(0.0, 0.0, 0), (0.00001, 0.0, 100), (0.00002, 0.0, 200)])
    assert low_speed_fraction(track, speed_threshold_mps=5.0) == pytest.approx(1.0)


def test_low_speed_fraction_all_fast():
    track = _track([(0.0, 0.0, 0), (0.1, 0.0, 100), (0.2, 0.0, 200)])
    assert low_speed_fraction(track, speed_threshold_mps=5.0) == pytest.approx(0.0)


def test_reporting_gaps_s():
    track = _track([(0.0, 0.0, 0), (0.0, 0.0, 60), (0.0, 0.0, 600)])
    gaps = reporting_gaps_s(track)
    assert list(gaps) == pytest.approx([60.0, 540.0])


def test_dead_reckoning_errors_zero_for_constant_velocity():
    track = _track([(0.0, 0.0, 0), (0.009, 0.0, 100), (0.018, 0.0, 200), (0.027, 0.0, 300)])
    errors = dead_reckoning_errors_m(track)
    assert errors.shape == (2,)
    assert errors[0] == pytest.approx(0.0, abs=5.0)
    assert errors[1] == pytest.approx(0.0, abs=5.0)


def test_dead_reckoning_errors_large_for_sudden_turn():
    track = _track(
        [(0.0, 0.0, 0), (0.009, 0.0, 100), (0.009, 0.1, 200)]  # abrupt eastward jump
    )
    errors = dead_reckoning_errors_m(track)
    assert errors[0] > 5000.0


def test_dead_reckoning_errors_empty_for_short_track():
    assert dead_reckoning_errors_m(_track([(0.0, 0.0, 0), (0.1, 0.0, 100)])).size == 0
