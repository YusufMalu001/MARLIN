"""The SAR-AIS association engine: for every SAR detection in a scene, finds
the AIS track whose interpolated position at the scene's acquisition time is
the best match, subject to a position + uncertainty gate, resolved as a
single global one-to-one assignment (so two detections never "win" the same
vessel track silently — see `_solve_assignment`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from marlin.ais.geo import haversine_distance_m
from marlin.ais.interpolate import interpolate_position
from marlin.ais.schemas import InterpolatedPosition
from marlin.fusion.schemas import (
    AssociationConfig,
    AssociationResult,
    AssociationStatus,
    UnmatchedReason,
)
from marlin.sar.schemas import SARDetection

# Large but finite: linear_sum_assignment handles a rectangular cost matrix
# fine, but a genuinely infeasible pair still needs *some* finite cost so the
# solver can place it when it has no better option; we then reject it in
# post-processing by comparing against the real gate distance.
_INFEASIBLE_COST = 1.0e9


def _candidate_positions(
    tracks: dict[str, pd.DataFrame], scene_time: pd.Timestamp
) -> dict[str, InterpolatedPosition]:
    candidates = {}
    for mmsi, track in tracks.items():
        if track.empty:
            continue
        candidates[mmsi] = interpolate_position(track, scene_time)
    return candidates


def _gate_radius_m(config: AssociationConfig, uncertainty_m: float) -> float:
    return config.max_gate_distance_m + config.uncertainty_multiplier * uncertainty_m


def _distance_matrix(
    detections: list[SARDetection], candidates: dict[str, InterpolatedPosition]
) -> np.ndarray:
    mmsis = list(candidates.keys())
    matrix = np.zeros((len(detections), len(mmsis)), dtype="float64")
    for i, detection in enumerate(detections):
        for j, mmsi in enumerate(mmsis):
            position = candidates[mmsi]
            matrix[i, j] = haversine_distance_m(
                detection.lat, detection.lon, position.lat, position.lon
            )
    return matrix


def _solve_assignment(
    distances: np.ndarray, gate_radii: np.ndarray
) -> dict[int, int]:
    """Hungarian-algorithm global assignment, minimizing total distance,
    with out-of-gate pairs penalized so heavily they're only ever chosen when
    there is truly no feasible alternative — and even then rejected
    afterward (see caller). Returns {detection_index: candidate_index}."""
    if distances.size == 0:
        return {}

    cost = np.where(distances <= gate_radii[np.newaxis, :], distances, _INFEASIBLE_COST)
    row_idx, col_idx = linear_sum_assignment(cost)
    return dict(zip(row_idx.tolist(), col_idx.tolist(), strict=True))


def _unmatched_reason(
    detection_idx: int,
    distances: np.ndarray,
    gate_radii: np.ndarray,
    config: AssociationConfig,
) -> UnmatchedReason:
    row = distances[detection_idx]
    nearest_idx = int(np.argmin(row))
    nearest_distance = float(row[nearest_idx])

    if nearest_distance > config.no_ais_search_radius_m:
        return UnmatchedReason.NO_AIS_AVAILABLE
    if nearest_distance <= gate_radii[nearest_idx]:
        # a plausible candidate existed within its own gate, but this
        # detection didn't get it — it lost a global tie-break/contention
        # to another detection, not a genuine absence of any match.
        return UnmatchedReason.UNCERTAIN
    return UnmatchedReason.ASSOCIATION_FAILURE


def associate_detections(
    detections: list[SARDetection],
    tracks: dict[str, pd.DataFrame],
    scene_time: pd.Timestamp,
    config: AssociationConfig | None = None,
) -> list[AssociationResult]:
    """Associates every detection in `detections` (all assumed to be from the
    same scene, at `scene_time`) against `tracks` (from
    `marlin.ais.tracks.build_tracks`), returning one `AssociationResult` per
    detection, in the same order."""
    config = config or AssociationConfig()

    if not detections:
        return []

    def _unmatched_result(detection: SARDetection, reason: UnmatchedReason) -> AssociationResult:
        return AssociationResult(
            scene_id=detection.scene_id,
            detect_scene_row=detection.detect_scene_row,
            detect_scene_column=detection.detect_scene_column,
            detection_lon=detection.lon,
            detection_lat=detection.lat,
            status=AssociationStatus.UNMATCHED,
            unmatched_reason=reason,
            n_candidates_considered=0,
        )

    candidates = _candidate_positions(tracks, scene_time)
    if not candidates:
        return [_unmatched_result(d, UnmatchedReason.NO_AIS_AVAILABLE) for d in detections]

    mmsis = list(candidates.keys())
    distances = _distance_matrix(detections, candidates)
    gate_radii = np.array(
        [_gate_radius_m(config, candidates[mmsi].uncertainty_m) for mmsi in mmsis]
    )
    assignment = _solve_assignment(distances, gate_radii)

    results = []
    for i, detection in enumerate(detections):
        assigned_j = assignment.get(i)
        in_gate = assigned_j is not None and distances[i, assigned_j] <= gate_radii[assigned_j]

        if in_gate:
            mmsi = mmsis[assigned_j]
            position = candidates[mmsi]
            results.append(
                AssociationResult(
                    scene_id=detection.scene_id,
                    detect_scene_row=detection.detect_scene_row,
                    detect_scene_column=detection.detect_scene_column,
                    detection_lon=detection.lon,
                    detection_lat=detection.lat,
                    status=AssociationStatus.MATCHED,
                    matched_mmsi=mmsi,
                    distance_m=float(distances[i, assigned_j]),
                    ais_uncertainty_m=position.uncertainty_m,
                    n_candidates_considered=len(mmsis),
                )
            )
        else:
            reason = _unmatched_reason(i, distances, gate_radii, config)
            result = _unmatched_result(detection, reason)
            results.append(result.model_copy(update={"n_candidates_considered": len(mmsis)}))

    return results
