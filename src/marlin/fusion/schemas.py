"""Shared schemas for module C (SAR-AIS association — the primary
contribution). See CLAUDE.md: never call an unmatched detection a "dark
vessel"; use "AIS-unmatched observation", and always carry an
`unmatched_reason` hypothesis.

This file holds two generations of schema side by side, deliberately kept
separate rather than merged:

- `AssociationConfig`/`AssociationResult` (below): the simple single-method
  engine in `engine.py`, used by the real end-to-end pipeline today.
- `MatchRecord`/`UnmatchedDetectionRecord`/`AssociationOutput` plus the three
  associator configs (further below): the `Associator` framework
  (`associator_base.py` and its three implementations) — the richer,
  calibrated, three-method research contribution. Both reuse the same
  `AssociationStatus`/`UnmatchedReason` vocabulary so CLAUDE.md's terminology
  rule only needs stating once.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict


class AssociationStatus(StrEnum):
    MATCHED = "matched"
    UNMATCHED = "unmatched"


class UnmatchedReason(StrEnum):
    ASSOCIATION_FAILURE = "association_failure"
    NON_VESSEL = "non_vessel"
    NO_AIS_AVAILABLE = "no_ais_available"
    UNCERTAIN = "uncertain"


class AssociationConfig(BaseModel):
    # Base gating radius in metres; a candidate beyond this (scaled further
    # by its own AIS uncertainty) can never be matched, however close it is
    # relative to other candidates.
    max_gate_distance_m: float = 1000.0
    # The candidate's AIS interpolation uncertainty is added to the gate,
    # scaled by this factor — a less certain AIS position gets more benefit
    # of the doubt before it's ruled out.
    uncertainty_multiplier: float = 2.0
    # Beyond this, a detection has no AIS coverage worth discussing at all
    # (distinguishes `no_ais_available` from a real `association_failure`).
    no_ais_search_radius_m: float = 50_000.0


class AssociationResult(BaseModel):
    """An association "deserves review" vocabulary note: `status` and
    `unmatched_reason` are hypotheses about why a SAR detection did or didn't
    pair with an AIS track — never a claim about what the detection *is*
    (e.g. `non_vessel` is a value this module leaves for a caller with
    detection-level classification; this module never sets it itself)."""

    model_config = ConfigDict(frozen=True)

    scene_id: str
    detect_scene_row: int
    detect_scene_column: int
    detection_lon: float
    detection_lat: float
    status: AssociationStatus
    matched_mmsi: str | None = None
    distance_m: float | None = None
    ais_uncertainty_m: float | None = None
    unmatched_reason: UnmatchedReason | None = None
    n_candidates_considered: int = 0


class MatchRecord(BaseModel):
    """One `Associator`-framework match. `confidence` is a calibrated match
    probability (see `calibration.py`), never a raw cost — a caller should
    never have to know what scale an associator's internal cost happens to
    use. `margin` and `ambiguous` surface assignment ambiguity directly,
    rather than making a caller re-derive it from the full cost matrix."""

    model_config = ConfigDict(frozen=True)

    det_id: str
    track_id: str
    cost: float
    confidence: float
    margin: float
    ambiguous: bool


class UnmatchedDetectionRecord(BaseModel):
    """`reason` reuses the shared 4-value `UnmatchedReason` exactly — see the
    module docstring. `evidence` is a human-readable string built from the
    real numbers behind the decision (e.g. actual distance vs actual gate),
    not a canned message, so it stays inspectable."""

    model_config = ConfigDict(frozen=True)

    det_id: str
    reason: UnmatchedReason
    evidence: str


@dataclass
class AssociationOutput:
    """The full result of one `Associator.associate()` call: a per-scene
    batch. `cost_matrix` is a plain `np.ndarray`, not a pydantic field - kept
    for diagnostics (e.g. the worked-example script), not for serialization.
    `det_ids`/`track_ids` give the matrix's row/column labels, in order."""

    matches: list[MatchRecord]
    unmatched_detections: list[UnmatchedDetectionRecord]
    unmatched_tracks: list[str]
    cost_matrix: np.ndarray
    det_ids: list[str]
    track_ids: list[str]


class FixedRadiusConfig(BaseModel):
    """Method 1: no motion model. Intended to be fed AIS observations from
    `marlin.data.observations.ais_observations_nearest_point` (the nearest
    *real* AIS fix, not interpolated) - see that function's docstring."""

    max_distance_m: float = 1000.0
    max_time_offset_s: float = 60.0
    # "independent_nn": each detection takes its closest in-gate candidate;
    # many detections may take the same candidate (many-to-one).
    # "greedy_one_to_one": pairs sorted by distance, claimed greedily, each
    # side used at most once. Deliberately *not* the Hungarian global
    # optimum - this is meant to be a weaker baseline than Method 3.
    assignment: Literal["independent_nn", "greedy_one_to_one"] = "independent_nn"


class SpatioTemporalConfig(BaseModel):
    """Method 2: motion-compensated position (via
    `marlin.data.observations.ais_observations_from_tracks`), gated by a
    region whose radius depends on time offset and speed. Independent
    nearest-neighbour only (no global assignment) - that is what
    distinguishes this from Method 3."""

    base_gate_m: float = 1000.0
    # Gate growth per second of time offset, scaled by the candidate's own
    # speed (so a faster, longer-silent track gets more benefit of the
    # doubt). Ignored entirely when `spatial_only` is set.
    speed_gate_factor: float = 1.0
    max_gate_m: float = 20_000.0
    # Used only when a candidate's velocity is unavailable (e.g. a
    # single-point track) and `spatial_only` is False.
    assumed_speed_mps: float = 5.0
    # Disables the speed/time-dependent gate growth entirely, leaving a
    # fixed `base_gate_m` radius - the "spatial-only vs spatiotemporal"
    # ablation this method is built to support.
    spatial_only: bool = False
    max_time_offset_s: float = 600.0


class UncertaintyAwareConfig(BaseModel):
    """Method 3. Cost weights are renormalized per-pair over whichever of
    D/T/V/C are actually available for that pair (see
    `uncertainty_aware_associator.py`'s module docstring) - these four
    defaults are a reasonable untuned starting point; `calibrate_weights()`
    (`calibration.py`) is how they should actually be set, written to
    `configs/weights.yaml`."""

    w_distance: float = 0.5
    w_time: float = 0.2
    w_velocity: float = 0.15
    w_class: float = 0.15
    use_uncertainty: bool = True
    # Only used when `use_uncertainty=False`: D_ij becomes plain Euclidean
    # distance (metres) divided by this fixed scale, for the ablation.
    fixed_distance_scale_m: float = 500.0
    # T_ij saturates as gap_s grows, with this time constant.
    time_saturation_s: float = 600.0
    # A pair beyond this is never even scored (hard gate, mainly for
    # performance and to keep the cost matrix meaningful - Mahalanobis
    # distance alone has no natural cutoff).
    max_gate_m: float = 5_000.0
    # Cost assigned to each dummy (unmatched) row/column in the augmented
    # assignment matrix - calibrated by `calibrate_weights()`.
    unmatched_cost_threshold: float = 6.0
    # A match is flagged `ambiguous` when its cost margin to the
    # second-best candidate is below this.
    ambiguity_margin_threshold: float = 0.5
    no_ais_search_radius_m: float = 50_000.0
    near_miss_sigma_multiplier: float = 3.0
    non_vessel_score_threshold: float = 0.3
    non_vessel_wind_speed_mps: float = 15.0
    non_vessel_shore_distance_km: float = 0.5
    confidence_intercept: float = 0.0
    confidence_slope: float = -1.0
