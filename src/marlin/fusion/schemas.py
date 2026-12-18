"""Shared schemas for module C (SAR-AIS association — the primary
contribution). See CLAUDE.md: never call an unmatched detection a "dark
vessel"; use "AIS-unmatched observation", and always carry an
`unmatched_reason` hypothesis.
"""

from __future__ import annotations

from enum import StrEnum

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
