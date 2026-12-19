"""Method 3: `UncertaintyAwareAssociator` - the full cost model, globally
optimal (Hungarian) assignment.

Cost `S_ij = w_d*D_ij + w_t*T_ij + w_v*V_ij + w_c*C_ij`, weights
renormalized *per pair* over whichever terms are actually available for
that pair, so a missing term is neutral (simply absent from the weighted
average), never a penalty:

- `D_ij`: squared Mahalanobis distance in a local metric plane, using the
  *combined* covariance (SAR position uncertainty + AIS prediction
  uncertainty, which grows with time offset/gap). Both `SarObservation` and
  `AisObservation` carry only a scalar `sigma_m` (not a full 2x2
  covariance) - a deliberate project-wide simplification (see
  `marlin.data.observations`'s own docstring) - so the combined covariance
  used here is isotropic, `diag(sigma_combined**2, sigma_combined**2)`. The
  Mahalanobis computation itself is written as a real 2x2 matrix inverse,
  not algebraically simplified for the isotropic case, so it needs no
  interface change if anisotropic covariances (e.g. SAR along/cross-track
  error) are ever added later. `use_uncertainty=False` switches `D_ij` to
  plain Euclidean distance / `fixed_distance_scale_m`, for the ablation.
- `T_ij`: a saturating function of the candidate's `gap_s`
  (`1 - exp(-gap_s / time_saturation_s)`).
- `V_ij`: velocity/course inconsistency - only computed when
  `SarObservation.heading_est` and `AisObservation.cog_deg` are both
  present. Honesty note: as of this project's real xView3 detections,
  `heading_est` is never populated (a single Sentinel-1 pass gives very
  limited motion information about a point detection), so in practice this
  term is disabled for every real pair today; it stays implemented for
  whichever detector eventually estimates heading.
- `C_ij = 1 - class_compatibility(...)`; when class info is missing on
  either side, `class_compatibility` returns `None` and this term is
  dropped from the per-pair renormalization - never treated as 0 (perfect
  match) or 1 (total mismatch).

Global assignment: the classic augmented bipartite-matching-with-rejection
formulation - an `(n_det+n_track) x (n_track+n_det)` cost matrix whose
extra rows/columns are each detection's/track's own "stay unmatched" option
at `unmatched_cost_threshold`, solved once with
`scipy.optimize.linear_sum_assignment`. This always has a feasible solution
(every real row/column has a finite option), so a hard gate beyond
`max_gate_m` can safely be `np.inf` without risking an infeasible matrix.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from marlin.data.observations import (
    AisObservation,
    SarObservation,
    VesselClass,
    class_compatibility,
    classify_length,
)
from marlin.fusion.associator_base import Associator, project_observations
from marlin.fusion.schemas import (
    AssociationOutput,
    MatchRecord,
    UncertaintyAwareConfig,
    UnmatchedDetectionRecord,
    UnmatchedReason,
)


def _mahalanobis_sq(delta: np.ndarray, cov_combined: np.ndarray) -> float:
    """Squared Mahalanobis distance for a 2-vector `delta` under a 2x2
    covariance - a real matrix inverse, not an isotropic shortcut, even
    though every covariance this project builds today happens to be
    isotropic (see module docstring)."""
    inv = np.linalg.inv(cov_combined)
    return float(delta @ inv @ delta)


def _term_time(ais: AisObservation, config: UncertaintyAwareConfig) -> float:
    gap_s = abs(ais.gap_s or 0.0)
    return 1.0 - math.exp(-gap_s / config.time_saturation_s)


def _term_velocity(sar: SarObservation, ais: AisObservation) -> float | None:
    if sar.heading_est is None or ais.cog_deg is None:
        return None
    diff = abs((sar.heading_est - ais.cog_deg + 180.0) % 360.0 - 180.0)
    return diff / 180.0


def _term_class(sar: SarObservation, ais: AisObservation) -> float | None:
    sar_class = classify_length(sar.est_length_m)
    if sar_class is VesselClass.UNKNOWN and ais.vessel_class is VesselClass.UNKNOWN:
        return None
    compatibility = class_compatibility(sar_class, ais.vessel_class)
    if compatibility is None:
        return None
    return 1.0 - compatibility


def _pair_cost(
    sar: SarObservation,
    ais: AisObservation,
    delta_xy: tuple[float, float],
    config: UncertaintyAwareConfig,
) -> float:
    if config.use_uncertainty:
        sigma_combined_sq = sar.sigma_m**2 + ais.sigma_m**2
        cov = np.array([[sigma_combined_sq, 0.0], [0.0, sigma_combined_sq]])
        distance_term = _mahalanobis_sq(np.array(delta_xy), cov)
    else:
        distance_term = math.hypot(*delta_xy) / config.fixed_distance_scale_m

    terms_and_weights = [
        (distance_term, config.w_distance),
        (_term_time(ais, config), config.w_time),
    ]

    velocity_term = _term_velocity(sar, ais)
    if velocity_term is not None:
        terms_and_weights.append((velocity_term, config.w_velocity))

    class_term = _term_class(sar, ais)
    if class_term is not None:
        terms_and_weights.append((class_term, config.w_class))

    total_weight = sum(w for _, w in terms_and_weights)
    if total_weight <= 0:
        return 0.0
    return sum(t * w for t, w in terms_and_weights) / total_weight


class UncertaintyAwareAssociator(Associator):
    def __init__(self, config: UncertaintyAwareConfig | None = None):
        self.config = config or UncertaintyAwareConfig()

    def associate(
        self, sar_obs: list[SarObservation], ais_obs: list[AisObservation]
    ) -> AssociationOutput:
        config = self.config
        det_ids = [o.det_id for o in sar_obs]
        track_ids = [o.track_id for o in ais_obs]
        n_det, n_track = len(sar_obs), len(ais_obs)

        cost_matrix = np.full((n_det, n_track), np.inf)
        distance_matrix = np.full((n_det, n_track), np.inf)
        if n_det and n_track:
            sar_xy, ais_xy, _ = project_observations(sar_obs, ais_obs)
            for i in range(n_det):
                for j in range(n_track):
                    delta = (sar_xy[i][0] - ais_xy[j][0], sar_xy[i][1] - ais_xy[j][1])
                    distance = math.hypot(*delta)
                    distance_matrix[i, j] = distance
                    if distance <= config.max_gate_m:
                        cost_matrix[i, j] = _pair_cost(sar_obs[i], ais_obs[j], delta, config)

        matched_track_of_det = self._solve_assignment(cost_matrix, config)

        matches: list[MatchRecord] = []
        unmatched_detections: list[UnmatchedDetectionRecord] = []
        matched_track_indices: set[int] = set()

        for i, detection in enumerate(sar_obs):
            assigned_j = matched_track_of_det.get(i)
            if assigned_j is not None:
                cost = float(cost_matrix[i, assigned_j])
                margin = self._margin(cost_matrix[i])
                matches.append(
                    MatchRecord(
                        det_id=detection.det_id,
                        track_id=track_ids[assigned_j],
                        cost=cost,
                        confidence=self._confidence(cost, config),
                        margin=margin,
                        ambiguous=margin < config.ambiguity_margin_threshold,
                    )
                )
                matched_track_indices.add(assigned_j)
            else:
                unmatched_detections.append(
                    self._unmatched_record(detection, distance_matrix[i], ais_obs, config)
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
    def _solve_assignment(
        cost_matrix: np.ndarray, config: UncertaintyAwareConfig
    ) -> dict[int, int]:
        """Augmented bipartite-matching-with-rejection: see module
        docstring. Returns {detection_index: track_index} for real matches
        only - a detection assigned to its own dummy column is simply
        absent from the returned dict."""
        n_det, n_track = cost_matrix.shape
        if n_det == 0 or n_track == 0:
            return {}

        size = n_det + n_track
        augmented = np.full((size, size), np.inf)
        augmented[:n_det, :n_track] = cost_matrix
        np.fill_diagonal(augmented[:n_det, n_track:], config.unmatched_cost_threshold)
        np.fill_diagonal(augmented[n_det:, :n_track], config.unmatched_cost_threshold)
        augmented[n_det:, n_track:] = 0.0

        row_idx, col_idx = linear_sum_assignment(augmented)
        assignment = {}
        for row, col in zip(row_idx.tolist(), col_idx.tolist(), strict=True):
            if row < n_det and col < n_track:
                assignment[row] = col
        return assignment

    @staticmethod
    def _margin(row: np.ndarray) -> float:
        finite = np.sort(row[np.isfinite(row)])
        if finite.size < 2:
            return math.inf
        return float(finite[1] - finite[0])

    @staticmethod
    def _confidence(cost: float, config: UncertaintyAwareConfig) -> float:
        z = config.confidence_intercept + config.confidence_slope * cost
        return 1.0 / (1.0 + math.exp(-z))

    @staticmethod
    def _unmatched_record(
        detection: SarObservation,
        distance_row: np.ndarray,
        ais_obs: list[AisObservation],
        config: UncertaintyAwareConfig,
    ) -> UnmatchedDetectionRecord:
        within_search = distance_row <= config.no_ais_search_radius_m
        if distance_row.size == 0 or not np.any(within_search):
            return UnmatchedDetectionRecord(
                det_id=detection.det_id,
                reason=UnmatchedReason.NO_AIS_AVAILABLE,
                evidence=f"no AIS candidate within {config.no_ais_search_radius_m:.0f}m",
            )

        nearest_j = int(np.argmin(distance_row))
        nearest_distance = float(distance_row[nearest_j])
        sigma_combined = math.sqrt(detection.sigma_m**2 + ais_obs[nearest_j].sigma_m**2)
        near_miss_radius = config.near_miss_sigma_multiplier * sigma_combined
        if nearest_distance <= near_miss_radius:
            return UnmatchedDetectionRecord(
                det_id=detection.det_id,
                reason=UnmatchedReason.UNCERTAIN,
                evidence=(
                    f"near-miss candidate at {nearest_distance:.0f}m "
                    f"(within {config.near_miss_sigma_multiplier:.0f}sigma="
                    f"{near_miss_radius:.0f}m) but lost the assignment"
                ),
            )

        looks_non_vessel = (
            detection.score < config.non_vessel_score_threshold
            or (
                detection.wind_speed is not None
                and detection.wind_speed > config.non_vessel_wind_speed_mps
            )
            or (
                detection.distance_to_shore_km is not None
                and detection.distance_to_shore_km < config.non_vessel_shore_distance_km
            )
        )
        if looks_non_vessel:
            return UnmatchedDetectionRecord(
                det_id=detection.det_id,
                reason=UnmatchedReason.NON_VESSEL,
                evidence=(
                    f"score={detection.score:.2f}, wind_speed={detection.wind_speed}, "
                    f"distance_to_shore_km={detection.distance_to_shore_km}"
                ),
            )

        return UnmatchedDetectionRecord(
            det_id=detection.det_id,
            reason=UnmatchedReason.ASSOCIATION_FAILURE,
            evidence=(
                f"nearest candidate at {nearest_distance:.0f}m, "
                f"outside {config.max_gate_m:.0f}m gate"
            ),
        )
