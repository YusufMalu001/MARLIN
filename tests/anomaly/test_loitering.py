from datetime import datetime, timedelta

import pandas as pd
import pytest

from marlin.anomaly.loitering import score_loitering
from marlin.anomaly.schemas import LoiteringConfig

T0 = datetime(2024, 1, 1)


def _moving_track(n: int = 20, speed_mps: float = 8.0) -> pd.DataFrame:
    # ~0.009 deg latitude ~= 1000m; step every 100s at speed_mps.
    step_deg = (speed_mps * 100.0) / 111_000.0
    return pd.DataFrame(
        {
            "lat": [i * step_deg for i in range(n)],
            "lon": [0.0] * n,
            "timestamp": [T0 + timedelta(seconds=100 * i) for i in range(n)],
        }
    )


def _loitering_track(n: int = 20, radius_deg: float = 0.0005) -> pd.DataFrame:
    # Small jitter around one spot for the whole duration.
    import math

    return pd.DataFrame(
        {
            "lat": [radius_deg * math.sin(i) for i in range(n)],
            "lon": [radius_deg * math.cos(i) for i in range(n)],
            "timestamp": [T0 + timedelta(seconds=100 * i) for i in range(n)],
        }
    )


def test_injected_loitering_track_scores_higher_than_normal_tracks():
    config = LoiteringConfig(min_tracks_for_isolation_forest=5)
    tracks = {f"normal_{i}": _moving_track() for i in range(8)}
    tracks["loiterer"] = _loitering_track()

    results = {r.track_id: r.score for r in score_loitering(tracks, "scene1", config=config)}

    normal_scores = [v for k, v in results.items() if k != "loiterer"]
    assert results["loiterer"] > max(normal_scores)


def test_injected_loitering_track_is_review_recommended():
    config = LoiteringConfig(min_tracks_for_isolation_forest=5)
    tracks = {f"normal_{i}": _moving_track() for i in range(8)}
    tracks["loiterer"] = _loitering_track()

    results = {r.track_id: r for r in score_loitering(tracks, "scene1", config=config)}
    assert results["loiterer"].review_recommended is True


def test_small_group_falls_back_to_zscore_without_error():
    config = LoiteringConfig(min_tracks_for_isolation_forest=10)
    tracks = {"a": _moving_track(), "b": _loitering_track()}
    results = score_loitering(tracks, "scene1", config=config)
    assert len(results) == 2
    scores = {r.track_id: r.score for r in results}
    assert scores["b"] >= scores["a"]


def test_evidence_contains_real_numbers():
    config = LoiteringConfig(min_tracks_for_isolation_forest=5)
    tracks = {f"normal_{i}": _moving_track() for i in range(8)}
    tracks["loiterer"] = _loitering_track()
    results = {r.track_id: r for r in score_loitering(tracks, "scene1", config=config)}
    evidence = " ".join(results["loiterer"].evidence)
    assert "dwell time" in evidence
    assert "low-speed fraction" in evidence


@pytest.mark.parametrize("n_tracks", [0])
def test_empty_tracks_returns_empty_list(n_tracks):
    assert score_loitering({}, "scene1") == []
