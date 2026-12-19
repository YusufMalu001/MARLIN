"""Category 1: AIS-unmatched observation scoring.

Takes Module C's `AssociationOutput` (its `unmatched_detections` list, plus
the full `cost_matrix`/`det_ids` it also returns) and the `SarObservation`s
behind each unmatched detection, and produces a review-priority
`AnomalyRecord` for each. Never a verdict about what the detection *is* -
`contributing_features` and `evidence` expose exactly the numbers the score
was built from, so a reviewer can check the reasoning, not just the number.
"""

from __future__ import annotations

import math

import numpy as np

from marlin.anomaly.schemas import AnomalyRecord, AnomalyType, UnmatchedScoringConfig
from marlin.data.observations import SarObservation
from marlin.fusion.schemas import UnmatchedDetectionRecord, UnmatchedReason

_BASE_SCORE_BY_REASON_FIELD = {
    UnmatchedReason.ASSOCIATION_FAILURE: "base_score_association_failure",
    UnmatchedReason.UNCERTAIN: "base_score_uncertain",
    UnmatchedReason.NO_AIS_AVAILABLE: "base_score_no_ais_available",
    UnmatchedReason.NON_VESSEL: "base_score_non_vessel",
}


def _row_margin(row: np.ndarray) -> float:
    """Same two-smallest-finite-values margin `UncertaintyAwareAssociator`
    uses internally - duplicated rather than imported, to keep this module
    decoupled from fusion internals (same spirit as `calibration.py`'s
    existing small duplication)."""
    finite = np.sort(row[np.isfinite(row)])
    if finite.size < 2:
        return math.inf
    return float(finite[1] - finite[0])


def _environmental_reliability(sar_obs: SarObservation, config: UnmatchedScoringConfig) -> float:
    """A confidence multiplier in `[config.min_environmental_reliability, 1]`
    - a statement about measurement reliability under adverse conditions
    (high wind, near-shore clutter), never about vessel behavior."""
    reliability = 1.0
    if sar_obs.wind_speed is not None and sar_obs.wind_speed > config.high_wind_speed_mps:
        reliability -= 0.5 * min(1.0, (sar_obs.wind_speed - config.high_wind_speed_mps) / 10.0)
    if (
        sar_obs.distance_to_shore_km is not None
        and sar_obs.distance_to_shore_km < config.near_shore_km
    ):
        reliability -= 0.5 * (1.0 - sar_obs.distance_to_shore_km / config.near_shore_km)
    return max(config.min_environmental_reliability, reliability)


def score_unmatched(
    records: list[UnmatchedDetectionRecord],
    sar_by_det_id: dict[str, SarObservation],
    cost_matrix: np.ndarray,
    det_ids: list[str],
    config: UnmatchedScoringConfig | None = None,
) -> list[AnomalyRecord]:
    """One `AnomalyRecord` per `UnmatchedDetectionRecord`. `cost_matrix`/
    `det_ids` are `AssociationOutput`'s own fields - the margin is read from
    the detection's *own row*, whether or not that row ended up matched, so
    even an unmatched detection's near-miss ambiguity is visible."""
    config = config or UnmatchedScoringConfig()
    det_id_to_row = {det_id: i for i, det_id in enumerate(det_ids)}

    output = []
    for record in records:
        sar_obs = sar_by_det_id[record.det_id]
        base_score = getattr(config, _BASE_SCORE_BY_REASON_FIELD[record.reason])

        row_idx = det_id_to_row.get(record.det_id)
        margin = _row_margin(cost_matrix[row_idx]) if row_idx is not None else math.inf
        margin_term = 1.0 / (1.0 + margin) if math.isfinite(margin) else 0.0

        reliability = _environmental_reliability(sar_obs, config)

        raw_score = (
            config.w_base_reason * base_score
            + config.w_detection_score * sar_obs.score
            + config.w_margin * margin_term
        )
        score = float(np.clip(raw_score * reliability, 0.0, 1.0))

        evidence = [
            f"unmatched_reason={record.reason.value}: {record.evidence}",
            f"detection score {sar_obs.score:.2f}",
            f"nearest-candidate margin {margin:.2f}"
            if math.isfinite(margin)
            else "no finite-cost candidate to compare against",
            f"environmental reliability {reliability:.2f}"
            + (
                f" (wind {sar_obs.wind_speed:.1f} m/s)"
                if sar_obs.wind_speed is not None and reliability < 1.0
                else ""
            ),
        ]

        output.append(
            AnomalyRecord(
                anomaly_type=AnomalyType.AIS_UNMATCHED,
                scene_id=sar_obs.scene_id,
                det_id=record.det_id,
                time=sar_obs.time,
                lon=sar_obs.lon,
                lat=sar_obs.lat,
                score=score,
                confidence=reliability,
                review_recommended=score >= config.review_threshold,
                evidence=evidence,
                contributing_features={
                    "base_score": base_score,
                    "detection_score": sar_obs.score,
                    "margin": margin if math.isfinite(margin) else -1.0,
                    "environmental_reliability": reliability,
                },
            )
        )
    return output
