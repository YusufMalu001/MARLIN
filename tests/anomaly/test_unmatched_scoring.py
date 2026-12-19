from datetime import datetime

import numpy as np

from marlin.anomaly.schemas import UnmatchedScoringConfig
from marlin.anomaly.unmatched_scoring import score_unmatched
from marlin.data.observations import SarObservation
from marlin.fusion.schemas import UnmatchedDetectionRecord, UnmatchedReason

T0 = datetime(2024, 1, 1)


def _sar(det_id: str, score: float = 0.8, wind_speed=None, distance_to_shore_km=None):
    return SarObservation(
        det_id=det_id,
        scene_id="scene1",
        lon=0.0,
        lat=0.0,
        time=T0,
        score=score,
        sigma_m=50.0,
        wind_speed=wind_speed,
        distance_to_shore_km=distance_to_shore_km,
    )


def test_association_failure_scores_higher_than_no_ais_available():
    config = UnmatchedScoringConfig()
    sar_by_det_id = {"d1": _sar("d1"), "d2": _sar("d2")}
    records = [
        UnmatchedDetectionRecord(
            det_id="d1", reason=UnmatchedReason.ASSOCIATION_FAILURE, evidence="candidate at 2000m"
        ),
        UnmatchedDetectionRecord(
            det_id="d2",
            reason=UnmatchedReason.NO_AIS_AVAILABLE,
            evidence="no candidate within 50km",
        ),
    ]
    cost_matrix = np.array([[1.0], [np.inf]])
    results = score_unmatched(records, sar_by_det_id, cost_matrix, ["d1", "d2"], config)
    scores = {r.det_id: r.score for r in results}
    assert scores["d1"] > scores["d2"]


def test_non_vessel_scores_lowest():
    config = UnmatchedScoringConfig()
    sar_by_det_id = {"d1": _sar("d1"), "d2": _sar("d2")}
    records = [
        UnmatchedDetectionRecord(
            det_id="d1", reason=UnmatchedReason.ASSOCIATION_FAILURE, evidence="x"
        ),
        UnmatchedDetectionRecord(det_id="d2", reason=UnmatchedReason.NON_VESSEL, evidence="x"),
    ]
    cost_matrix = np.array([[1.0], [1.0]])
    results = score_unmatched(records, sar_by_det_id, cost_matrix, ["d1", "d2"], config)
    scores = {r.det_id: r.score for r in results}
    assert scores["d2"] < scores["d1"]


def test_small_margin_increases_score():
    config = UnmatchedScoringConfig()
    sar_by_det_id = {"d1": _sar("d1"), "d2": _sar("d2")}
    records = [
        UnmatchedDetectionRecord(det_id="d1", reason=UnmatchedReason.UNCERTAIN, evidence="x"),
        UnmatchedDetectionRecord(det_id="d2", reason=UnmatchedReason.UNCERTAIN, evidence="x"),
    ]
    # d1: two very close costs (contested near-miss, small margin).
    # d2: two far-apart costs (large margin).
    cost_matrix = np.array([[1.0, 1.01], [1.0, 5.0]])
    results = score_unmatched(records, sar_by_det_id, cost_matrix, ["d1", "d2"], config)
    scores = {r.det_id: r.score for r in results}
    assert scores["d1"] > scores["d2"]


def test_high_wind_reduces_confidence_and_score():
    config = UnmatchedScoringConfig()
    calm = _sar("d1", wind_speed=5.0)
    windy = _sar("d2", wind_speed=30.0)
    sar_by_det_id = {"d1": calm, "d2": windy}
    records = [
        UnmatchedDetectionRecord(
            det_id="d1", reason=UnmatchedReason.ASSOCIATION_FAILURE, evidence="x"
        ),
        UnmatchedDetectionRecord(
            det_id="d2", reason=UnmatchedReason.ASSOCIATION_FAILURE, evidence="x"
        ),
    ]
    cost_matrix = np.array([[1.0], [1.0]])
    results = score_unmatched(records, sar_by_det_id, cost_matrix, ["d1", "d2"], config)
    by_id = {r.det_id: r for r in results}
    assert by_id["d2"].confidence < by_id["d1"].confidence
    assert by_id["d2"].score < by_id["d1"].score


def test_review_recommended_follows_threshold():
    config = UnmatchedScoringConfig(review_threshold=0.9)
    sar_by_det_id = {"d1": _sar("d1")}
    records = [
        UnmatchedDetectionRecord(det_id="d1", reason=UnmatchedReason.NON_VESSEL, evidence="x")
    ]
    cost_matrix = np.array([[1.0]])
    results = score_unmatched(records, sar_by_det_id, cost_matrix, ["d1"], config)
    assert results[0].review_recommended is False
