"""Method 2: `SpatioTemporalAssociator`. Uses the motion-compensated AIS
position at acquisition time (`marlin.data.observations.
ais_observations_from_tracks`, i.e. dead reckoning / interpolation), and
gates candidates by a region whose radius grows with the candidate's own
time offset and speed - a track silent for longer, or moving faster, gets
more benefit of the doubt before being ruled out. Independent
nearest-neighbour only (no global assignment) - that is what distinguishes
this from Method 3's full uncertainty-aware, globally-optimal assignment.
`SpatioTemporalConfig.spatial_only` disables the speed/time-dependent gate
growth entirely, which is the "spatial-only vs spatiotemporal" ablation
this method exists to support.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from marlin.data.observations import AisObservation, SarObservation
from marlin.fusion.associator_base import Associator, project_observations
from marlin.fusion.schemas import (
    AssociationOutput,
    MatchRecord,
    SpatioTemporalConfig,
    UnmatchedDetectionRecord,
    UnmatchedReason,
)


def _candidate_speed_mps(ais: AisObservation, config: SpatioTemporalConfig) -> float:
    if ais.velocity_north_mps is not None and ais.velocity_east_mps is not None:
        return math.hypot(ais.velocity_north_mps, ais.velocity_east_mps)
    return config.assumed_speed_mps


def _gate_radius_m(ais: AisObservation, config: SpatioTemporalConfig) -> float:
    if config.spatial_only:
        return config.base_gate_m
    gap_s = abs(ais.gap_s or 0.0)
    speed = _candidate_speed_mps(ais, config)
    growth = config.speed_gate_factor * speed * gap_s
    return min(config.base_gate_m + growth, config.max_gate_m)


class SpatioTemporalAssociator(Associator):
    def __init__(self, config: SpatioTemporalConfig | None = None):
        self.config = config or SpatioTemporalConfig()

    def associate(
        self, sar_obs: list[SarObservation], ais_obs: list[AisObservation]
    ) -> AssociationOutput:
        config = self.config
        det_ids = [o.det_id for o in sar_obs]
        track_ids = [o.track_id for o in ais_obs]
        n_det, n_track = len(sar_obs), len(ais_obs)

        if n_det == 0 or n_track == 0:
            unmatched = [
                UnmatchedDetectionRecord(
                    det_id=d.det_id,
                    reason=UnmatchedReason.NO_AIS_AVAILABLE,
                    evidence="no AIS candidates in this scene",
                )
                for d in sar_obs
            ]
            return AssociationOutput(
                matches=[],
                unmatched_detections=unmatched,
                unmatched_tracks=list(track_ids),
                cost_matrix=np.zeros((n_det, n_track)),
                det_ids=det_ids,
                track_ids=track_ids,
            )

        sar_xy, ais_xy, _ = project_observations(sar_obs, ais_obs)
        in_time = [
            j for j, ais in enumerate(ais_obs) if abs(ais.gap_s or 0.0) <= config.max_time_offset_s
        ]

        cost_matrix = np.full((n_det, n_track), np.inf)
        for i in range(n_det):
            for j in range(n_track):
                cost_matrix[i, j] = math.hypot(
                    sar_xy[i][0] - ais_xy[j][0], sar_xy[i][1] - ais_xy[j][1]
                )

        matches: list[MatchRecord] = []
        matched_track_indices: set[int] = set()
        unmatched_detections: list[UnmatchedDetectionRecord] = []

        if in_time:
            in_time_points = np.array([ais_xy[j] for j in in_time])
            tree = cKDTree(in_time_points)
            for i, detection in enumerate(sar_obs):
                point = np.array(sar_xy[i])
                # query everything within the widest possible gate among
                # in-time candidates, then filter per-candidate below (each
                # candidate's own gate can differ by its own speed/gap).
                max_possible_gate = max(_gate_radius_m(ais_obs[j], config) for j in in_time)
                nearby = tree.query_ball_point(point, r=max_possible_gate)
                best_j, best_distance = None, math.inf
                for local_idx in nearby:
                    j = in_time[local_idx]
                    distance = cost_matrix[i, j]
                    if distance <= _gate_radius_m(ais_obs[j], config) and distance < best_distance:
                        best_j, best_distance = j, distance

                if best_j is not None:
                    matches.append(
                        MatchRecord(
                            det_id=detection.det_id,
                            track_id=track_ids[best_j],
                            cost=best_distance,
                            confidence=max(
                                0.0, 1.0 - best_distance / _gate_radius_m(ais_obs[best_j], config)
                            ),
                            margin=0.0,
                            ambiguous=False,
                        )
                    )
                    matched_track_indices.add(best_j)
                else:
                    unmatched_detections.append(
                        self._unmatched_record(detection, i, cost_matrix, ais_obs, config)
                    )
        else:
            for detection in sar_obs:
                unmatched_detections.append(
                    UnmatchedDetectionRecord(
                        det_id=detection.det_id,
                        reason=UnmatchedReason.NO_AIS_AVAILABLE,
                        evidence="no AIS candidate within the configured time offset",
                    )
                )

        unmatched_tracks = [
            track_ids[j] for j in range(n_track) if j not in matched_track_indices
        ]

        return AssociationOutput(
            matches=matches,
            unmatched_detections=unmatched_detections,
            unmatched_tracks=unmatched_tracks,
            cost_matrix=cost_matrix,
            det_ids=det_ids,
            track_ids=track_ids,
        )

    @staticmethod
    def _unmatched_record(
        detection: SarObservation,
        i: int,
        cost_matrix: np.ndarray,
        ais_obs: list[AisObservation],
        config: SpatioTemporalConfig,
    ) -> UnmatchedDetectionRecord:
        row = cost_matrix[i]
        if np.all(np.isinf(row)):
            return UnmatchedDetectionRecord(
                det_id=detection.det_id,
                reason=UnmatchedReason.NO_AIS_AVAILABLE,
                evidence="no AIS candidate within the configured time offset",
            )
        nearest_j = int(np.argmin(row))
        nearest_distance = float(row[nearest_j])
        gate = _gate_radius_m(ais_obs[nearest_j], config)
        return UnmatchedDetectionRecord(
            det_id=detection.det_id,
            reason=UnmatchedReason.ASSOCIATION_FAILURE,
            evidence=f"nearest candidate at {nearest_distance:.0f}m, outside its {gate:.0f}m gate",
        )
