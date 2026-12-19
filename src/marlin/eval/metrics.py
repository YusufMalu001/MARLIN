"""Evaluation metrics for one `Associator.associate()` call, scored against
a scenario's simulator-provided ground truth (`det_id -> mmsi | reason`, see
`marlin.fusion.simulate`/`marlin.fusion.calibration`). Every function here is
pure: no file I/O, no randomness - `marlin.eval.harness` is what runs an
associator and calls these; `scripts/run_ablations.py` is what writes files.

Per CLAUDE.md and `marlin.fusion.simulate`'s own docstring: every number these
functions produce describes a SIMULATION-BASED benchmark (simulated AIS over
real SAR ground truth), never real-world association performance.
"""

from __future__ import annotations

import pandas as pd

from marlin.fusion.schemas import AssociationOutput, UnmatchedReason


def ground_truth_match_map(ground_truth: pd.DataFrame) -> dict[str, str]:
    """`det_id -> mmsi` for every truly-matched ground-truth row. Shared by
    `marlin.fusion.calibration` and here so the two never drift apart."""
    return {row.det_id: row.mmsi for row in ground_truth.itertuples() if pd.notna(row.mmsi)}


def ground_truth_reason_map(ground_truth: pd.DataFrame) -> dict[str, str]:
    """`det_id -> reason` for every truly-unmatched ground-truth row (`reason`
    is one of the simulator's two defined categories, `no_ais_available` or
    `non_vessel` - never set for a truly-matched detection)."""
    return {row.det_id: row.reason for row in ground_truth.itertuples() if pd.notna(row.reason)}


def association_prf1(output: AssociationOutput, ground_truth: pd.DataFrame) -> dict[str, float]:
    """Precision/recall/F1 of predicted (det_id, track_id) pairs against
    ground truth - a match counts as correct only if it pairs a detection
    with exactly its ground-truth track."""
    gt_by_det = ground_truth_match_map(ground_truth)
    true_positives = sum(1 for m in output.matches if gt_by_det.get(m.det_id) == m.track_id)
    predicted_positive = len(output.matches)
    actual_positive = len(gt_by_det)

    precision = true_positives / predicted_positive if predicted_positive else 0.0
    recall = true_positives / actual_positive if actual_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def assignment_accuracy(output: AssociationOutput, ground_truth: pd.DataFrame) -> float:
    """Fraction of *all* detections (matched and unmatched) whose predicted
    disposition is exactly correct: a truly-matched detection must be matched
    to its real track; a truly-unmatched detection must be left unmatched (by
    any reason - this does not require the reason itself to be right, see
    `unmatched_reason_accuracy` for that). Deliberately distinct from
    precision/recall, which only score the predicted-positive set and so
    never penalize a detection the associator wrongly leaves unmatched."""
    gt_by_det = ground_truth_match_map(ground_truth)
    total = len(ground_truth)
    if total == 0:
        return 0.0

    matched_track_of_det = {m.det_id: m.track_id for m in output.matches}
    unmatched_det_ids = {u.det_id for u in output.unmatched_detections}

    correct = 0
    for row in ground_truth.itertuples():
        true_track = gt_by_det.get(row.det_id)
        if true_track is not None:
            if matched_track_of_det.get(row.det_id) == true_track:
                correct += 1
        elif row.det_id in unmatched_det_ids:
            correct += 1
    return correct / total


def many_to_one_violations(output: AssociationOutput) -> int:
    """Count of track_ids claimed by more than one detection - structurally
    impossible for a Hungarian/global-assignment associator, but possible for
    an independent-nearest-neighbour one. Reported as a real diagnostic, not
    silently prevented."""
    track_counts: dict[str, int] = {}
    for match in output.matches:
        track_counts[match.track_id] = track_counts.get(match.track_id, 0) + 1
    return sum(count - 1 for count in track_counts.values() if count > 1)


def ambiguous_match_rate(output: AssociationOutput) -> float:
    """Fraction of matches flagged `ambiguous`. Honesty note: `FixedRadiusAssociator`
    and `SpatioTemporalAssociator` never compute a real margin (both always set
    `ambiguous=False`), so this is structurally 0.0 for them - not a real finding
    about those methods' ambiguity, just a byproduct of their simpler design."""
    if not output.matches:
        return 0.0
    return sum(1 for m in output.matches if m.ambiguous) / len(output.matches)


def false_unmatched_rate(output: AssociationOutput, ground_truth: pd.DataFrame) -> float:
    """Of detections that ARE truly matched in ground truth, the fraction the
    associator wrongly leaves unmatched ("false unmatched alerts")."""
    gt_by_det = ground_truth_match_map(ground_truth)
    if not gt_by_det:
        return 0.0
    matched_det_ids = {m.det_id for m in output.matches}
    false_unmatched = sum(1 for det_id in gt_by_det if det_id not in matched_det_ids)
    return false_unmatched / len(gt_by_det)


def no_ais_precision_recall(
    output: AssociationOutput, ground_truth: pd.DataFrame
) -> dict[str, float]:
    """Precision/recall of predicted `NO_AIS_AVAILABLE` against ground
    truth's `reason == "no_ais_available"` - the simulator's category for a
    real vessel with no AIS track at all."""
    gt_reasons = ground_truth_reason_map(ground_truth)
    true_no_ais = {
        det_id for det_id, reason in gt_reasons.items() if reason == "no_ais_available"
    }
    predicted_no_ais = {
        u.det_id
        for u in output.unmatched_detections
        if u.reason == UnmatchedReason.NO_AIS_AVAILABLE
    }

    true_positives = len(true_no_ais & predicted_no_ais)
    precision = true_positives / len(predicted_no_ais) if predicted_no_ais else 0.0
    recall = true_positives / len(true_no_ais) if true_no_ais else 0.0
    return {"precision": precision, "recall": recall}


def unmatched_reason_accuracy(output: AssociationOutput, ground_truth: pd.DataFrame) -> float:
    """Of detections with a DEFINED ground-truth reason (`no_ais_available` or
    `non_vessel`), the fraction where the associator's predicted
    `UnmatchedReason` string matches it exactly. Detections the associator
    matched, or left unmatched for a reason ground truth doesn't define
    (`association_failure`/`uncertain` - real possibilities for a real
    out-of-gate or contested candidate, which the simulator's ground truth has
    no category for), are excluded from the denominator entirely."""
    gt_reasons = ground_truth_reason_map(ground_truth)
    if not gt_reasons:
        return 0.0
    predicted_reason = {u.det_id: u.reason.value for u in output.unmatched_detections}
    correct = sum(
        1 for det_id, reason in gt_reasons.items() if predicted_reason.get(det_id) == reason
    )
    return correct / len(gt_reasons)


def reliability_bins(
    output: AssociationOutput, ground_truth: pd.DataFrame, n_bins: int = 10
) -> list[dict[str, float]]:
    """Bins each match's `(confidence, is_correct)` pair into `n_bins`
    equal-width `[0, 1]` bins. Returns one dict per non-empty bin:
    `bin_low`, `bin_high`, `mean_confidence`, `empirical_accuracy`, `count`."""
    gt_by_det = ground_truth_match_map(ground_truth)
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for match in output.matches:
        is_correct = gt_by_det.get(match.det_id) == match.track_id
        bin_index = min(int(match.confidence * n_bins), n_bins - 1)
        bins[bin_index].append((match.confidence, is_correct))

    results = []
    for i, bucket in enumerate(bins):
        if not bucket:
            continue
        confidences = [c for c, _ in bucket]
        correctness = [1.0 if correct else 0.0 for _, correct in bucket]
        results.append(
            {
                "bin_low": i / n_bins,
                "bin_high": (i + 1) / n_bins,
                "mean_confidence": sum(confidences) / len(confidences),
                "empirical_accuracy": sum(correctness) / len(correctness),
                "count": len(bucket),
            }
        )
    return results


def expected_calibration_error(bins: list[dict[str, float]]) -> float:
    """Standard ECE: the count-weighted mean absolute gap between each bin's
    mean predicted confidence and its empirical accuracy. `0.0` with no bins
    (nothing to calibrate, not "perfectly calibrated")."""
    total = sum(b["count"] for b in bins)
    if total == 0:
        return 0.0
    return sum(
        b["count"] * abs(b["mean_confidence"] - b["empirical_accuracy"]) for b in bins
    ) / total
