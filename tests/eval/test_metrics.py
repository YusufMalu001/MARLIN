import numpy as np
import pandas as pd

from marlin.eval.metrics import (
    ambiguous_match_rate,
    assignment_accuracy,
    association_prf1,
    expected_calibration_error,
    false_unmatched_rate,
    many_to_one_violations,
    no_ais_precision_recall,
    reliability_bins,
    unmatched_reason_accuracy,
)
from marlin.fusion.schemas import (
    AssociationOutput,
    MatchRecord,
    UnmatchedDetectionRecord,
    UnmatchedReason,
)


def _ground_truth(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _output(matches, unmatched_detections, unmatched_tracks=()) -> AssociationOutput:
    return AssociationOutput(
        matches=matches,
        unmatched_detections=unmatched_detections,
        unmatched_tracks=list(unmatched_tracks),
        cost_matrix=np.zeros((0, 0)),
        det_ids=[],
        track_ids=[],
    )


def _match(det_id: str, track_id: str, confidence: float = 0.9, ambiguous: bool = False):
    return MatchRecord(
        det_id=det_id, track_id=track_id, cost=0.1, confidence=confidence, margin=1.0,
        ambiguous=ambiguous,
    )


def _unmatched(det_id: str, reason: UnmatchedReason, evidence: str = "test"):
    return UnmatchedDetectionRecord(det_id=det_id, reason=reason, evidence=evidence)


def test_association_prf1_counts_correct_and_wrong_matches():
    gt = _ground_truth(
        [
            {"det_id": "A", "mmsi": "t1", "reason": None},
            {"det_id": "B", "mmsi": "t2", "reason": None},
        ]
    )
    output = _output([_match("A", "t1"), _match("B", "t3")], [])  # B matched to wrong track
    metrics = association_prf1(output, gt)
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5


def test_assignment_accuracy_counts_correct_matches_and_correct_unmatches():
    gt = _ground_truth(
        [
            {"det_id": "A", "mmsi": "t1", "reason": None},
            {"det_id": "B", "mmsi": None, "reason": "no_ais_available"},
        ]
    )
    output = _output(
        [_match("A", "t1")], [_unmatched("B", UnmatchedReason.NO_AIS_AVAILABLE)]
    )
    assert assignment_accuracy(output, gt) == 1.0


def test_assignment_accuracy_penalizes_false_unmatched():
    gt = _ground_truth([{"det_id": "A", "mmsi": "t1", "reason": None}])
    output = _output([], [_unmatched("A", UnmatchedReason.ASSOCIATION_FAILURE)])
    assert assignment_accuracy(output, gt) == 0.0


def test_many_to_one_violations_counts_extra_claims():
    output = _output([_match("A", "t1"), _match("B", "t1"), _match("C", "t1")], [])
    assert many_to_one_violations(output) == 2


def test_many_to_one_violations_zero_when_one_to_one():
    output = _output([_match("A", "t1"), _match("B", "t2")], [])
    assert many_to_one_violations(output) == 0


def test_ambiguous_match_rate():
    output = _output(
        [_match("A", "t1", ambiguous=True), _match("B", "t2", ambiguous=False)], []
    )
    assert ambiguous_match_rate(output) == 0.5


def test_ambiguous_match_rate_zero_with_no_matches():
    assert ambiguous_match_rate(_output([], [])) == 0.0


def test_false_unmatched_rate():
    gt = _ground_truth(
        [
            {"det_id": "A", "mmsi": "t1", "reason": None},
            {"det_id": "B", "mmsi": "t2", "reason": None},
        ]
    )
    output = _output([_match("A", "t1")], [_unmatched("B", UnmatchedReason.UNCERTAIN)])
    assert false_unmatched_rate(output, gt) == 0.5


def test_no_ais_precision_recall():
    gt = _ground_truth(
        [
            {"det_id": "A", "mmsi": None, "reason": "no_ais_available"},
            {"det_id": "B", "mmsi": None, "reason": "non_vessel"},
        ]
    )
    output = _output(
        [],
        [
            _unmatched("A", UnmatchedReason.NO_AIS_AVAILABLE),
            _unmatched("B", UnmatchedReason.NO_AIS_AVAILABLE),  # wrong, should be non_vessel
        ],
    )
    result = no_ais_precision_recall(output, gt)
    assert result["precision"] == 0.5  # 1 correct out of 2 predicted no_ais
    assert result["recall"] == 1.0  # the 1 true no_ais was found


def test_unmatched_reason_accuracy_excludes_undefined_reasons():
    gt = _ground_truth(
        [
            {"det_id": "A", "mmsi": None, "reason": "no_ais_available"},
            {"det_id": "B", "mmsi": None, "reason": "non_vessel"},
        ]
    )
    output = _output(
        [],
        [
            _unmatched("A", UnmatchedReason.NO_AIS_AVAILABLE),  # correct
            _unmatched("B", UnmatchedReason.ASSOCIATION_FAILURE),  # wrong
        ],
    )
    assert unmatched_reason_accuracy(output, gt) == 0.5


def test_reliability_bins_groups_by_confidence():
    gt = _ground_truth(
        [
            {"det_id": "A", "mmsi": "t1", "reason": None},
            {"det_id": "B", "mmsi": "t2", "reason": None},
        ]
    )
    output = _output(
        [_match("A", "t1", confidence=0.95), _match("B", "t3", confidence=0.95)], []
    )
    bins = reliability_bins(output, gt, n_bins=10)
    assert len(bins) == 1
    assert bins[0]["count"] == 2
    assert bins[0]["empirical_accuracy"] == 0.5  # one correct, one wrong, both confident


def test_expected_calibration_error_zero_when_perfectly_calibrated():
    bins = [
        {"mean_confidence": 0.5, "empirical_accuracy": 0.5, "count": 10},
        {"mean_confidence": 0.9, "empirical_accuracy": 0.9, "count": 10},
    ]
    assert expected_calibration_error(bins) == 0.0


def test_expected_calibration_error_weighted_by_count():
    bins = [
        {"mean_confidence": 0.9, "empirical_accuracy": 0.5, "count": 10},  # gap 0.4
        {"mean_confidence": 0.9, "empirical_accuracy": 0.9, "count": 90},  # gap 0.0
    ]
    assert expected_calibration_error(bins) == 0.04  # 10/100 * 0.4


def test_expected_calibration_error_zero_with_no_bins():
    assert expected_calibration_error([]) == 0.0
