from datetime import datetime, timedelta

import pandas as pd

from marlin.anomaly.schemas import SpeedAnomalyConfig
from marlin.anomaly.speed_anomaly import score_speed_anomaly

T0 = datetime(2024, 1, 1)


def _track_with_speed(speed_mps: float, n: int = 10) -> pd.DataFrame:
    step_deg = (speed_mps * 100.0) / 111_000.0
    return pd.DataFrame(
        {
            "lat": [i * step_deg for i in range(n)],
            "lon": [0.0] * n,
            "timestamp": [T0 + timedelta(seconds=100 * i) for i in range(n)],
        }
    )


def test_speed_spike_track_scores_higher_than_normal_peers():
    config = SpeedAnomalyConfig(min_tracks_for_lof=1000)  # force LOF off, isolate z-score
    tracks = {f"normal_{i}": _track_with_speed(8.0) for i in range(6)}
    tracks["spike"] = _track_with_speed(40.0)

    results = {r.track_id: r.score for r in score_speed_anomaly(tracks, "scene1", config=config)}
    normal_scores = [v for k, v in results.items() if k != "spike"]
    assert results["spike"] > max(normal_scores)


def test_review_recommended_follows_threshold():
    config = SpeedAnomalyConfig(min_tracks_for_lof=1000, review_threshold=0.99)
    tracks = {f"normal_{i}": _track_with_speed(8.0) for i in range(6)}
    tracks["spike"] = _track_with_speed(40.0)
    results = {r.track_id: r for r in score_speed_anomaly(tracks, "scene1", config=config)}
    assert results["spike"].review_recommended is False


def test_evidence_contains_real_numbers():
    config = SpeedAnomalyConfig(min_tracks_for_lof=1000)
    tracks = {f"normal_{i}": _track_with_speed(8.0) for i in range(6)}
    tracks["spike"] = _track_with_speed(40.0)
    results = {r.track_id: r for r in score_speed_anomaly(tracks, "scene1", config=config)}
    evidence = " ".join(results["spike"].evidence)
    assert "mean speed" in evidence
    assert "z-score" in evidence


def test_identical_speeds_give_zero_zscore():
    tracks = {f"normal_{i}": _track_with_speed(8.0) for i in range(6)}
    results = score_speed_anomaly(tracks, "scene1")
    for r in results:
        assert r.contributing_features["mad_zscore"] == 0.0
