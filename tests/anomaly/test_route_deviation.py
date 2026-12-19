from datetime import datetime, timedelta

import pandas as pd

from marlin.anomaly.route_deviation import score_route_deviation
from marlin.anomaly.schemas import RouteDeviationConfig

T0 = datetime(2024, 1, 1)


def _straight_track(n: int = 10, lat0: float = 0.0, lon0: float = 0.0) -> pd.DataFrame:
    step_deg = 0.01
    return pd.DataFrame(
        {
            "lat": [lat0 + i * step_deg for i in range(n)],
            "lon": [lon0] * n,
            "timestamp": [T0 + timedelta(seconds=100 * i) for i in range(n)],
        }
    )


def _zigzag_track(n: int = 10, lat0: float = 1.0, lon0: float = 1.0) -> pd.DataFrame:
    step_deg = 0.01
    return pd.DataFrame(
        {
            "lat": [lat0 + i * step_deg for i in range(n)],
            "lon": [lon0 + (0.02 if i % 2 == 0 else -0.02) for i in range(n)],
            "timestamp": [T0 + timedelta(seconds=100 * i) for i in range(n)],
        }
    )


def test_zigzag_track_scores_higher_dead_reckoning_error_than_straight_track():
    config = RouteDeviationConfig()
    tracks = {"straight": _straight_track(), "zigzag": _zigzag_track()}
    results = {r.track_id: r for r in score_route_deviation(tracks, "scene1", config)}
    assert (
        results["zigzag"].contributing_features["mean_dead_reckoning_error_m"]
        > results["straight"].contributing_features["mean_dead_reckoning_error_m"]
    )
    assert results["zigzag"].score > results["straight"].score


def test_evidence_contains_real_numbers():
    config = RouteDeviationConfig()
    tracks = {"straight": _straight_track(), "zigzag": _zigzag_track()}
    results = {r.track_id: r for r in score_route_deviation(tracks, "scene1", config)}
    evidence = " ".join(results["straight"].evidence)
    assert "dead-reckoning" in evidence
    assert "DBSCAN" in evidence


def test_single_track_does_not_error_on_dbscan():
    config = RouteDeviationConfig()
    tracks = {"only": _straight_track()}
    results = score_route_deviation(tracks, "scene1", config)
    assert len(results) == 1


def test_empty_tracks_returns_empty_list():
    assert score_route_deviation({}, "scene1") == []


def test_short_track_handled_without_error():
    short = pd.DataFrame(
        {"lat": [0.0, 0.01], "lon": [0.0, 0.0], "timestamp": [T0, T0 + timedelta(seconds=100)]}
    )
    results = score_route_deviation({"short": short}, "scene1")
    assert results[0].contributing_features["mean_dead_reckoning_error_m"] == 0.0
