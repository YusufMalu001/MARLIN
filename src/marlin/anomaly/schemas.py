"""Shared schemas for module D (maritime anomaly intelligence).

`AnomalyRecord.evidence` enforces the project's wording policy structurally:
its validator raises if any forbidden phrase (`marlin.anomaly.wording`)
appears, so no code path can construct a record that violates it - this is a
guarantee, not just a tested convention (see `tests/anomaly/test_wording.py`
for the test that also scans a real generated pipeline's output, belt and
braces).
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, field_validator

from marlin.anomaly.wording import find_forbidden_phrases


class AnomalyType(StrEnum):
    AIS_UNMATCHED = "ais_unmatched"
    LOITERING = "loitering"
    ROUTE_DEVIATION = "route_deviation"
    SPEED_ANOMALY = "speed_anomaly"
    TRANSMISSION_GAP = "transmission_gap"


class AnomalyRecord(BaseModel):
    """One scored anomaly observation. `score` is a review-priority score in
    `[0, 1]` - never a verdict (see CLAUDE.md's terminology rule). Exactly
    one of `det_id`/`track_id` is set for most categories (a SAR detection
    for `AIS_UNMATCHED`, an AIS track for everything else), both may be set
    when a category can tie a trajectory anomaly to a specific detection."""

    model_config = ConfigDict(frozen=True)

    anomaly_type: AnomalyType
    scene_id: str
    det_id: str | None = None
    track_id: str | None = None
    time: datetime | None = None
    lon: float | None = None
    lat: float | None = None
    score: float
    confidence: float
    review_recommended: bool
    evidence: list[str]
    contributing_features: dict[str, float]

    @field_validator("evidence")
    @classmethod
    def _no_forbidden_wording(cls, evidence: list[str]) -> list[str]:
        for text in evidence:
            found = find_forbidden_phrases(text)
            if found:
                raise ValueError(
                    f"evidence text uses forbidden wording {found}: {text!r} "
                    "(an anomaly score means 'deserves review', never a verdict)"
                )
        return evidence


class UnmatchedScoringConfig(BaseModel):
    """Category 1: AIS-unmatched observation scoring. Base scores by
    `UnmatchedReason`, each in `[0, 1]` - `ASSOCIATION_FAILURE`/`UNCERTAIN`
    highest (a real near-miss AIS candidate existed), `NO_AIS_AVAILABLE`
    moderate (plausibly just an unequipped vessel), `NON_VESSEL` low (likely
    not a real vessel at all - little to review)."""

    base_score_association_failure: float = 0.75
    base_score_uncertain: float = 0.7
    base_score_no_ais_available: float = 0.45
    base_score_non_vessel: float = 0.1
    # Weight on the detection's own confidence score and on the cost-matrix
    # margin (a small margin = a genuinely contested near-miss) in the final
    # blended score - both renormalized the same way Method 3's cost terms
    # are (a missing term, e.g. no margin computable, is dropped, not zeroed).
    w_base_reason: float = 0.5
    w_detection_score: float = 0.25
    w_margin: float = 0.25
    # Wind speed (m/s) and shore distance (km) beyond which "environmental
    # reliability" (a confidence multiplier, never a behavioral claim) starts
    # discounting the score - noisier SAR/AIS conditions, not more suspicious.
    high_wind_speed_mps: float = 15.0
    near_shore_km: float = 1.0
    min_environmental_reliability: float = 0.5
    review_threshold: float = 0.5


class LoiteringConfig(BaseModel):
    """Category 2. `IsolationForest` fit per `VesselClass` group on
    `[dwell_time_s, low_speed_fraction, mean_speed_mps]`."""

    dwell_radius_m: float = 500.0
    low_speed_threshold_mps: float = 0.5
    isolation_forest_n_estimators: int = 100
    isolation_forest_contamination: float = 0.1
    random_state: int = 0
    # Below this many tracks in a class group, IsolationForest's fit is too
    # unstable to trust - fall back to a z-score on dwell_time alone instead,
    # documented as a data-sparsity fallback, not hidden.
    min_tracks_for_isolation_forest: int = 10
    fallback_zscore_threshold: float = 2.0
    review_threshold: float = 0.6


class RouteDeviationConfig(BaseModel):
    """Category 3: combines mean dead-reckoning prediction error (primary,
    interpretable) with DBSCAN route-cluster membership (a point labeled
    DBSCAN noise counts as off the "typical route")."""

    dbscan_eps_m: float = 2000.0
    dbscan_min_samples: int = 5
    # Normalizes dead-reckoning error (metres) onto a comparable [0,1]-ish
    # scale before blending with the DBSCAN noise flag.
    dead_reckoning_error_scale_m: float = 1000.0
    w_dead_reckoning: float = 0.5
    w_dbscan_noise: float = 0.5
    review_threshold: float = 0.6


class SpeedAnomalyConfig(BaseModel):
    """Category 4: primary robust MAD z-score vs `VesselClass` peers, cross-
    checked with `LocalOutlierFactor` over `[speed_mean, speed_std]`."""

    # The standard constant making MAD a consistent estimator of std under
    # normality (1 / Phi^-1(3/4)) - the usual robust-statistics convention.
    mad_consistency_constant: float = 1.4826
    zscore_scale: float = 4.0  # normalizes |z| onto a [0,1]-ish score
    lof_n_neighbors: int = 20
    w_zscore: float = 0.6
    w_lof: float = 0.4
    min_tracks_for_lof: int = 21  # > lof_n_neighbors
    review_threshold: float = 0.6


class TransmissionGapConfig(BaseModel):
    """Category 5: each track's own gap durations build a per-track
    median/MAD baseline (pure statistics - no ML detector needed here)."""

    mad_consistency_constant: float = 1.4826
    gap_zscore_scale: float = 4.0
    min_gaps_for_self_baseline: int = 3
    # Fallback when a track has too few gaps to self-baseline: flag against
    # this fixed duration instead (documented degenerate case, not hidden).
    fallback_gap_threshold_s: float = 3600.0
    review_threshold: float = 0.6
