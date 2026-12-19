from datetime import datetime, timedelta

import pandas as pd

from marlin.anomaly.schemas import TransmissionGapConfig
from marlin.anomaly.transmission_gap import score_transmission_gaps

T0 = datetime(2024, 1, 1)


def _track_with_gap(regular_interval_s: float, gap_s: float, n_regular: int = 10) -> pd.DataFrame:
    timestamps = [T0 + timedelta(seconds=regular_interval_s * i) for i in range(n_regular)]
    last = timestamps[-1]
    timestamps.append(last + timedelta(seconds=gap_s))
    return pd.DataFrame(
        {
            "lat": [0.0] * len(timestamps),
            "lon": [0.0] * len(timestamps),
            "timestamp": timestamps,
        }
    )


def test_oversized_gap_scores_high_relative_to_own_baseline():
    config = TransmissionGapConfig()
    track = _track_with_gap(regular_interval_s=60.0, gap_s=3600.0)
    results = score_transmission_gaps({"t1": track}, "scene1", config)
    assert results[0].score > 0.5


def test_normal_regular_track_scores_low():
    config = TransmissionGapConfig()
    # All gaps identical -> MAD is 0 -> degenerate branch, worst_gap == median.
    track = _track_with_gap(regular_interval_s=60.0, gap_s=60.0)
    results = score_transmission_gaps({"t1": track}, "scene1", config)
    assert results[0].score == 0.0


def test_too_few_gaps_uses_fallback_threshold():
    config = TransmissionGapConfig(min_gaps_for_self_baseline=5, fallback_gap_threshold_s=100.0)
    track = pd.DataFrame(
        {"lat": [0.0, 0.0], "lon": [0.0, 0.0], "timestamp": [T0, T0 + timedelta(seconds=5000)]}
    )
    results = score_transmission_gaps({"t1": track}, "scene1", config)
    assert "fallback threshold" in " ".join(results[0].evidence)
    assert results[0].score > 0.5


def test_single_point_track_produces_no_record():
    track = pd.DataFrame({"lat": [0.0], "lon": [0.0], "timestamp": [T0]})
    assert score_transmission_gaps({"t1": track}, "scene1") == []
