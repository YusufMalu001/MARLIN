"""Weight and confidence calibration for `UncertaintyAwareAssociator`
(Method 3). The four cost weights are fit via a simple logistic regression
on labeled (detection, candidate) pairs built from `marlin.fusion.simulate`
scenarios over the official xView3 TRAIN scenes; the unmatched-cost
threshold and the confidence-calibration intercept/slope are both chosen
on the official VALIDATION scenes, never on train - and the xView3 test
split (`public.csv`) is never touched anywhere in this module.

Per CLAUDE.md and `marlin.fusion.simulate`'s own module docstring: this
calibrates against SIMULATED AIS over REAL SAR ground-truth vessels, not
real AIS. Every number this module produces must be reported as exactly
that - a simulation-based calibration, not validated real-world
association performance. `scripts/calibrate_fusion_weights.py` is the
I/O-handling entry point; this module stays pure (no file reads, no
randomness of its own - `generate_scenario`'s seeded randomness happens
before a `ScenarioObservations` reaches here).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from marlin.ais.tracks import build_tracks
from marlin.data.observations import (
    AisObservation,
    SarObservation,
    ais_observations_from_tracks,
    sar_observations_from_detections,
)
from marlin.fusion.associator_base import project_observations
from marlin.fusion.schemas import UncertaintyAwareConfig
from marlin.fusion.simulate import ScenarioResult
from marlin.fusion.uncertainty_aware_associator import (
    UncertaintyAwareAssociator,
    _mahalanobis_sq,
    _pair_cost,
    _term_class,
    _term_time,
    _term_velocity,
)

# A floor so the logistic-regression fit can never zero out a term
# entirely (a weight of exactly 0 would silently disable that whole cost
# component at inference time, which the fit itself cannot know is
# undesirable from pairwise labels alone).
MIN_WEIGHT = 0.01

DEFAULT_THRESHOLD_CANDIDATES: tuple[float, ...] = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0)
DEFAULT_NEGATIVE_RADIUS_M = 20_000.0


@dataclass
class ScenarioObservations:
    """One simulated scenario's SAR/AIS observations (already converted to
    the Associator framework's schema) plus its ground truth. This is the
    unit calibration works over - `scenario_observations_from_result`
    builds it from `marlin.fusion.simulate.generate_scenario`'s output."""

    sar_obs: list[SarObservation]
    ais_obs: list[AisObservation]
    ground_truth: pd.DataFrame  # columns: det_id, mmsi, reason


def scenario_observations_from_result(result: ScenarioResult) -> ScenarioObservations:
    """Converts one `generate_scenario()` result into
    `SarObservation`/`AisObservation` lists, reading the query time back
    from the detections' own `acquisition_time` column (added to
    `simulate.py` precisely so this conversion needs no separate parameter).
    """
    sar_obs = sar_observations_from_detections(result.detections)
    if len(result.detections):
        query_time = pd.Timestamp(result.detections["acquisition_time"].iloc[0])
    else:
        query_time = pd.Timestamp.now()
    tracks = build_tracks(result.ais_messages) if not result.ais_messages.empty else {}
    ais_obs = ais_observations_from_tracks(tracks, query_time)
    return ScenarioObservations(sar_obs=sar_obs, ais_obs=ais_obs, ground_truth=result.ground_truth)


def _ground_truth_match_map(ground_truth: pd.DataFrame) -> dict[str, str]:
    return {
        row.det_id: row.mmsi for row in ground_truth.itertuples() if pd.notna(row.mmsi)
    }


def _raw_features(
    sar: SarObservation,
    ais: AisObservation,
    delta_xy: tuple[float, float],
    config: UncertaintyAwareConfig,
) -> tuple[float, float, float, float, float, float]:
    """`(D, T, V, C, v_available, c_available)` - the raw, unweighted terms
    `UncertaintyAwareAssociator` combines, for the logistic regression's
    feature matrix. `V`/`C` are imputed to 0.0 (neutral) when unavailable,
    with an availability flag alongside so the fit can account for that
    rather than being silently misled by the imputed value."""
    sigma_combined_sq = sar.sigma_m**2 + ais.sigma_m**2
    cov = np.array([[sigma_combined_sq, 0.0], [0.0, sigma_combined_sq]])
    d = _mahalanobis_sq(np.array(delta_xy), cov)
    t = _term_time(ais, config)
    v = _term_velocity(sar, ais)
    c = _term_class(sar, ais)
    return d, t, (v or 0.0), (c or 0.0), float(v is not None), float(c is not None)


def build_labeled_pairs(
    scenario: ScenarioObservations,
    config: UncertaintyAwareConfig,
    negative_radius_m: float = DEFAULT_NEGATIVE_RADIUS_M,
) -> pd.DataFrame:
    """One row per (detection, candidate) pair within `negative_radius_m`,
    with the raw `(d, t, v, c, v_avail, c_avail)` feature tuple and a 1/0
    ground-truth match label. Pairs beyond the radius are dropped entirely
    (not labeled 0) - a generous but bounded negative sample, documented
    as a pragmatic simplification rather than exhaustive negative mining.
    """
    columns = ["d", "t", "v", "c", "v_avail", "c_avail", "label"]
    sar_obs, ais_obs = scenario.sar_obs, scenario.ais_obs
    if not sar_obs or not ais_obs:
        return pd.DataFrame(columns=columns)

    sar_xy, ais_xy, _ = project_observations(sar_obs, ais_obs)
    gt_by_det = _ground_truth_match_map(scenario.ground_truth)

    rows = []
    for i, sar in enumerate(sar_obs):
        for j, ais in enumerate(ais_obs):
            delta = (sar_xy[i][0] - ais_xy[j][0], sar_xy[i][1] - ais_xy[j][1])
            distance = math.hypot(*delta)
            if distance > negative_radius_m:
                continue
            d, t, v, c, v_avail, c_avail = _raw_features(sar, ais, delta, config)
            label = 1.0 if gt_by_det.get(sar.det_id) == ais.track_id else 0.0
            rows.append(
                {
                    "d": d,
                    "t": t,
                    "v": v,
                    "c": c,
                    "v_avail": v_avail,
                    "c_avail": c_avail,
                    "label": label,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def fit_weights(pairs: pd.DataFrame) -> dict[str, float]:
    """Fits `LogisticRegression(label ~ d, t, v, c, v_avail, c_avail)`,
    then converts the `d`/`t`/`v`/`c` coefficients into positive cost
    weights: a higher feature value should mean "less likely to match", so
    a well-fit regression's coefficients on them come out negative;
    weights are `max(-coefficient, MIN_WEIGHT)`, normalized to sum to 1.
    This is a simple, textbook calibration method - not a constrained
    optimizer - and is documented as such; `v_avail`/`c_avail`'s own
    coefficients are nuisance terms that make the fit robust to the 0.0
    imputation and are not part of the final weights."""
    if pairs.empty or pairs["label"].nunique() < 2:
        raise ValueError(
            "not enough labeled pairs to fit weights (need both positive and negative examples)"
        )

    x = pairs[["d", "t", "v", "c", "v_avail", "c_avail"]].to_numpy()
    y = pairs["label"].to_numpy()
    model = LogisticRegression(max_iter=1000)
    model.fit(x, y)

    coefficients = model.coef_[0]
    raw_weights = {
        "w_distance": -coefficients[0],
        "w_time": -coefficients[1],
        "w_velocity": -coefficients[2],
        "w_class": -coefficients[3],
    }
    floored = {key: max(value, MIN_WEIGHT) for key, value in raw_weights.items()}
    total = sum(floored.values())
    return {key: value / total for key, value in floored.items()}


def _scenario_prf1(scenario: ScenarioObservations, config: UncertaintyAwareConfig) -> dict:
    """Precision/recall/F1 of `UncertaintyAwareAssociator(config)` on one
    scenario, scored against the simulator's own ground truth - a match is
    correct only if it pairs a detection with exactly its ground-truth
    track, matching `marlin.fusion.simulate`'s own `det_id -> mmsi`
    contract."""
    output = UncertaintyAwareAssociator(config).associate(scenario.sar_obs, scenario.ais_obs)
    gt_by_det = _ground_truth_match_map(scenario.ground_truth)

    true_positives = sum(1 for m in output.matches if gt_by_det.get(m.det_id) == m.track_id)
    predicted_positive = len(output.matches)
    actual_positive = len(gt_by_det)

    precision = true_positives / predicted_positive if predicted_positive else 0.0
    recall = true_positives / actual_positive if actual_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def sweep_unmatched_threshold(
    scenarios: list[ScenarioObservations],
    base_config: UncertaintyAwareConfig,
    candidate_thresholds: tuple[float, ...] = DEFAULT_THRESHOLD_CANDIDATES,
) -> tuple[float, dict[str, float]]:
    """Picks the `unmatched_cost_threshold` (from `candidate_thresholds`)
    that maximizes mean F1 across `scenarios` - intended to be called with
    the official VALIDATION scenes, never TRAIN. Returns
    `(best_threshold, metrics_at_best)`."""
    best_threshold = candidate_thresholds[0]
    best_metrics = {"precision": 0.0, "recall": 0.0, "f1": -1.0}

    for threshold in candidate_thresholds:
        config = base_config.model_copy(update={"unmatched_cost_threshold": threshold})
        per_scenario = [_scenario_prf1(s, config) for s in scenarios]
        mean_metrics = {
            key: float(np.mean([m[key] for m in per_scenario])) if per_scenario else 0.0
            for key in ("precision", "recall", "f1")
        }
        if mean_metrics["f1"] > best_metrics["f1"]:
            best_threshold = threshold
            best_metrics = mean_metrics

    return best_threshold, best_metrics


def fit_confidence_calibration(
    scenarios: list[ScenarioObservations],
    config: UncertaintyAwareConfig,
    negative_radius_m: float = DEFAULT_NEGATIVE_RADIUS_M,
) -> tuple[float, float]:
    """Platt-scaling-style confidence calibration:
    `LogisticRegression(label ~ cost)`, fit on `scenarios`' (detection,
    candidate) pairs using the *already-weighted* pair cost (`config` must
    already carry the fitted weights and threshold) - intended to be
    called on the VALIDATION scenes. Returns `(intercept, slope)` for
    `UncertaintyAwareConfig.confidence_intercept`/`confidence_slope`; falls
    back to the config's current defaults if there isn't enough label
    variety to fit (e.g. an all-positive or all-negative validation set)."""
    costs: list[float] = []
    labels: list[float] = []

    for scenario in scenarios:
        sar_obs, ais_obs = scenario.sar_obs, scenario.ais_obs
        if not sar_obs or not ais_obs:
            continue
        sar_xy, ais_xy, _ = project_observations(sar_obs, ais_obs)
        gt_by_det = _ground_truth_match_map(scenario.ground_truth)
        for i, sar in enumerate(sar_obs):
            for j, ais in enumerate(ais_obs):
                delta = (sar_xy[i][0] - ais_xy[j][0], sar_xy[i][1] - ais_xy[j][1])
                if math.hypot(*delta) > negative_radius_m:
                    continue
                costs.append(_pair_cost(sar, ais, delta, config))
                labels.append(1.0 if gt_by_det.get(sar.det_id) == ais.track_id else 0.0)

    if len(set(labels)) < 2:
        return config.confidence_intercept, config.confidence_slope

    x = np.array(costs).reshape(-1, 1)
    y = np.array(labels)
    model = LogisticRegression(max_iter=1000)
    model.fit(x, y)
    return float(model.intercept_[0]), float(model.coef_[0][0])


def calibrate_weights(
    train_scenarios: list[ScenarioObservations],
    val_scenarios: list[ScenarioObservations],
    *,
    negative_radius_m: float = DEFAULT_NEGATIVE_RADIUS_M,
    threshold_candidates: tuple[float, ...] = DEFAULT_THRESHOLD_CANDIDATES,
) -> dict:
    """The full calibration pipeline: fit weights on TRAIN; pick the
    unmatched-cost threshold and the confidence calibration on VALIDATION
    (never on train, never on the xView3 test split). Returns the report
    dict `scripts/calibrate_fusion_weights.py` writes to
    `configs/weights.yaml`."""
    base_config = UncertaintyAwareConfig()

    train_pairs = pd.concat(
        [build_labeled_pairs(s, base_config, negative_radius_m) for s in train_scenarios],
        ignore_index=True,
    )
    weights = fit_weights(train_pairs)

    weighted_config = base_config.model_copy(update=weights)
    best_threshold, val_metrics = sweep_unmatched_threshold(
        val_scenarios, weighted_config, threshold_candidates
    )
    calibrated_config = weighted_config.model_copy(
        update={"unmatched_cost_threshold": best_threshold}
    )

    intercept, slope = fit_confidence_calibration(
        val_scenarios, calibrated_config, negative_radius_m
    )

    return {
        "weights": weights,
        "unmatched_cost_threshold": best_threshold,
        "confidence_intercept": intercept,
        "confidence_slope": slope,
        "validation_metrics": val_metrics,
        "n_train_pairs": int(len(train_pairs)),
        "n_train_positive_pairs": int(train_pairs["label"].sum()) if len(train_pairs) else 0,
    }
