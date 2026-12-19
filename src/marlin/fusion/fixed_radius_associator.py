"""Method 1: `FixedRadiusAssociator` - the baseline. No motion model: a
detection matches an AIS candidate if the candidate's position (as given -
see `FixedRadiusConfig`'s docstring on the intended "no motion model"
input) is within `max_distance_m` and `gap_s` is within `max_time_offset_s`.
No uncertainty, no Mahalanobis, no velocity/class terms - deliberately the
simplest possible method, so it is a genuine lower bound to compare Methods
2 and 3 against.
"""

from __future__ import annotations

import math

import numpy as np

from marlin.data.observations import AisObservation, SarObservation
from marlin.fusion.associator_base import Associator, project_observations
from marlin.fusion.schemas import (
    AssociationOutput,
    FixedRadiusConfig,
    MatchRecord,
    UnmatchedDetectionRecord,
    UnmatchedReason,
)


def _euclidean_m(p: tuple[float, float], q: tuple[float, float]) -> float:
    return math.hypot(p[0] - q[0], p[1] - q[1])


class FixedRadiusAssociator(Associator):
    def __init__(self, config: FixedRadiusConfig | None = None):
        self.config = config or FixedRadiusConfig()

    def associate(
        self, sar_obs: list[SarObservation], ais_obs: list[AisObservation]
    ) -> AssociationOutput:
        config = self.config
        det_ids = [o.det_id for o in sar_obs]
        track_ids = [o.track_id for o in ais_obs]
        sar_xy, ais_xy, _ = project_observations(sar_obs, ais_obs)

        n_det, n_track = len(sar_obs), len(ais_obs)
        cost_matrix = [[math.inf] * n_track for _ in range(n_det)]
        in_gate: list[tuple[int, int, float]] = []
        for i in range(n_det):
            for j in range(n_track):
                if abs(ais_obs[j].gap_s or 0.0) > config.max_time_offset_s:
                    continue
                distance = _euclidean_m(sar_xy[i], ais_xy[j])
                cost_matrix[i][j] = distance
                if distance <= config.max_distance_m:
                    in_gate.append((i, j, distance))

        if config.assignment == "independent_nn":
            assignment = self._independent_nn(n_det, in_gate)
        else:
            assignment = self._greedy_one_to_one(in_gate)

        matches = []
        matched_det_indices = set()
        matched_track_indices = set()
        for i, j in assignment.items():
            cost = cost_matrix[i][j]
            matches.append(
                MatchRecord(
                    det_id=det_ids[i],
                    track_id=track_ids[j],
                    cost=cost,
                    # no calibrated probability model for this baseline
                    # method - a simple, documented linear falloff within
                    # the gate stands in for it.
                    confidence=max(0.0, 1.0 - cost / max(config.max_distance_m, 1e-9)),
                    margin=0.0,
                    ambiguous=False,
                )
            )
            matched_det_indices.add(i)
            matched_track_indices.add(j)

        unmatched_detections = []
        for i, det in enumerate(sar_obs):
            if i in matched_det_indices:
                continue
            row = cost_matrix[i]
            if n_track == 0 or all(math.isinf(c) for c in row):
                reason = UnmatchedReason.NO_AIS_AVAILABLE
                evidence = "no AIS candidate within the configured time offset"
            else:
                nearest_j = min(range(n_track), key=lambda j: row[j])
                reason = UnmatchedReason.ASSOCIATION_FAILURE
                evidence = (
                    f"nearest candidate at {row[nearest_j]:.0f}m, "
                    f"outside the {config.max_distance_m:.0f}m gate"
                )
            unmatched_detections.append(
                UnmatchedDetectionRecord(det_id=det.det_id, reason=reason, evidence=evidence)
            )

        unmatched_tracks = [
            track_ids[j] for j in range(n_track) if j not in matched_track_indices
        ]

        return AssociationOutput(
            matches=matches,
            unmatched_detections=unmatched_detections,
            unmatched_tracks=unmatched_tracks,
            cost_matrix=_to_numpy(cost_matrix, n_det, n_track),
            det_ids=det_ids,
            track_ids=track_ids,
        )

    @staticmethod
    def _independent_nn(
        n_det: int, in_gate: list[tuple[int, int, float]]
    ) -> dict[int, int]:
        best: dict[int, tuple[int, float]] = {}
        for i, j, distance in in_gate:
            if i not in best or distance < best[i][1]:
                best[i] = (j, distance)
        return {i: j for i, (j, _) in best.items()}

    @staticmethod
    def _greedy_one_to_one(in_gate: list[tuple[int, int, float]]) -> dict[int, int]:
        assignment: dict[int, int] = {}
        used_tracks: set[int] = set()
        for i, j, _distance in sorted(in_gate, key=lambda t: t[2]):
            if i in assignment or j in used_tracks:
                continue
            assignment[i] = j
            used_tracks.add(j)
        return assignment


def _to_numpy(cost_matrix: list[list[float]], n_det: int, n_track: int) -> np.ndarray:
    if n_det == 0 or n_track == 0:
        return np.zeros((n_det, n_track))
    return np.array(cost_matrix, dtype="float64")
