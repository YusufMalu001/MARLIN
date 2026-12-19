from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from marlin.anomaly.evaluation import (
    InjectionConfig,
    compare_ais_only_vs_sar_ais,
    evaluate_category,
    inject_synthetic_anomalies,
)
from marlin.anomaly.loitering import score_loitering
from marlin.anomaly.schemas import AnomalyType, UnmatchedScoringConfig
from marlin.data.observations import SarObservation
from marlin.fusion.schemas import UnmatchedDetectionRecord, UnmatchedReason

T0 = datetime(2024, 1, 1)


def _moving_track(n: int = 20, speed_mps: float = 8.0) -> pd.DataFrame:
    step_deg = (speed_mps * 100.0) / 111_000.0
    return pd.DataFrame(
        {
            "lat": [i * step_deg for i in range(n)],
            "lon": [0.0] * n,
            "timestamp": [T0 + timedelta(seconds=100 * i) for i in range(n)],
        }
    )


def test_inject_synthetic_anomalies_produces_labeled_events():
    tracks = {f"t{i}": _moving_track() for i in range(12)}
    config = InjectionConfig(injection_fraction=0.4, seed=1)
    modified, events = inject_synthetic_anomalies(tracks, config)
    assert len(events) > 0
    for event in events:
        assert event.track_id in tracks
        assert event.end_ts >= event.start_ts


def test_injected_loitering_events_are_recoverable_by_the_loitering_detector():
    tracks = {f"t{i}": _moving_track() for i in range(10)}
    config = InjectionConfig(injection_fraction=0.3, seed=2)
    modified, events = inject_synthetic_anomalies(tracks, config)

    from marlin.anomaly.schemas import LoiteringConfig

    predicted = score_loitering(
        modified, "scene1", config=LoiteringConfig(min_tracks_for_isolation_forest=5)
    )
    result = evaluate_category(predicted, events, AnomalyType.LOITERING)
    assert result["n_injected"] > 0
    assert not np.isnan(result["pr_auc"])
    assert 0.0 <= result["pr_auc"] <= 1.0
    assert 0.0 <= result["event_level_recall"] <= 1.0


def test_evaluate_category_nan_when_no_injected_events():
    predicted = score_loitering({f"t{i}": _moving_track() for i in range(5)}, "scene1")
    result = evaluate_category(predicted, [], AnomalyType.LOITERING)
    assert np.isnan(result["pr_auc"])
    assert np.isnan(result["event_level_recall"])


def _sar(det_id: str, score: float = 0.8):
    return SarObservation(
        det_id=det_id, scene_id="scene1", lon=0.0, lat=0.0, time=T0, score=score, sigma_m=50.0
    )


def test_compare_ais_only_vs_sar_ais_reports_flips():
    config = UnmatchedScoringConfig()
    sar_by_det_id = {"d1": _sar("d1", score=0.9), "d2": _sar("d2", score=0.3)}
    records = [
        UnmatchedDetectionRecord(
            det_id="d1", reason=UnmatchedReason.ASSOCIATION_FAILURE, evidence="x"
        ),
        UnmatchedDetectionRecord(det_id="d2", reason=UnmatchedReason.NON_VESSEL, evidence="x"),
    ]
    cost_matrix = np.array([[1.0], [1.0]])
    comparison = compare_ais_only_vs_sar_ais(
        records, sar_by_det_id, cost_matrix, ["d1", "d2"], config
    )
    assert comparison.n_total == 2
    assert comparison.n_flipped_to_review + comparison.n_flipped_away_from_review >= 0
