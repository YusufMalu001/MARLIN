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
    combine_cost,
    pairwise_terms,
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

    Uses `uncertainty_aware_associator.pairwise_terms` (vectorized) rather
    than a per-pair Python loop - real xView3 scenes under the simulator's
    density multiplier run to several hundred vessels, where a per-pair
    loop (each doing its own `np.linalg.inv` call) was measured to take
    minutes; see that module's docstring."""
    columns = ["d", "t", "v", "c", "v_avail", "c_avail", "label"]
    sar_obs, ais_obs = scenario.sar_obs, scenario.ais_obs
    if not sar_obs or not ais_obs:
        return pd.DataFrame(columns=columns)

    sar_xy, ais_xy, _ = project_observations(sar_obs, ais_obs)
    terms = pairwise_terms(sar_obs, ais_obs, sar_xy, ais_xy, config)
    within = terms["distance_m"] <= negative_radius_m

    gt_by_det = _ground_truth_match_map(scenario.ground_truth)
    det_ids = np.array([o.det_id for o in sar_obs])
    track_ids = np.array([o.track_id for o in ais_obs])
    gt_track = np.array([gt_by_det.get(det_id) for det_id in det_ids], dtype=object)
    label_matrix = (gt_track[:, None] == track_ids[None, :]).astype(float)

    rows_i, cols_j = np.where(within)
    return pd.DataFrame(
        {
            "d": terms["D"][rows_i, cols_j],
            "t": terms["T"][rows_i, cols_j],
            "v": terms["V"][rows_i, cols_j],
            "c": terms["C"][rows_i, cols_j],
            "v_avail": terms["v_avail"][rows_i, cols_j].astype(float),
            "c_avail": terms["c_avail"][rows_i, cols_j].astype(float),
            "label": label_matrix[rows_i, cols_j],
        },
        columns=columns,
    )


def fit_weights(pairs: pd.DataFrame) -> dict[str, float]:
    """Fits `LogisticRegression(label ~ d, t, v, c, v_avail, c_avail)`,
    then converts the `d`/`t`/`v`/`c` coefficients into positive cost
    weights: a higher feature value should mean "less likely to match", so
    a well-fit regression's coefficients on them come out negative;
    weights are `max(-coefficient, MIN_WEIGHT)`, normalized to sum to 1.
    This is a simple, textbook calibration method - not a constrained
    optimizer - and is documented as such; `v_avail`/`c_avail`'s own
    coefficients are nuisance terms that make the fit robust to the 0.0
    imputation and are not part of the final weights.

    The raw features are on wildly different scales - squared Mahalanobis
    distance `d` can run into the hundreds of thousands over a 20km
    negative-mining radius, while `t`/`v`/`c` live in `[0, 1]` - so fitting
    on the raw features directly lets `LogisticRegression`'s L2 penalty
    swamp `d` down to near zero (confirmed: an unscaled fit against real
    train scenes gave `d` the same floored weight as the unavailable `v`/`c`
    terms, which is not a real finding about the data, just a scaling
    artifact). Features are divided by their training-set std before
    fitting, and the fitted coefficients divided back by that same std to
    recover weights that apply correctly to the *raw* D/T/V/C values
    `combine_cost` actually uses at inference time."""
    if pairs.empty or pairs["label"].nunique() < 2:
        raise ValueError(
            "not enough labeled pairs to fit weights (need both positive and negative examples)"
        )

    x = pairs[["d", "t", "v", "c", "v_avail", "c_avail"]].to_numpy()
    y = pairs["label"].to_numpy()
    feature_std = x.std(axis=0)
    feature_std[feature_std == 0] = 1.0  # a constant column (e.g. v never available)
    model = LogisticRegression(max_iter=1000)
    model.fit(x / feature_std, y)

    coefficients = model.coef_[0] / feature_std
    raw_weights = {
        "w_distance": float(-coefficients[0]),
        "w_time": float(-coefficients[1]),
        "w_velocity": float(-coefficients[2]),
        "w_class": float(-coefficients[3]),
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
    variety to fit (e.g. an all-positive or all-negative validation set).

    Uses the same vectorized `pairwise_terms`/`combine_cost` path as
    `build_labeled_pairs` rather than a per-pair Python loop - see that
    function's docstring for why."""
    costs: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for scenario in scenarios:
        sar_obs, ais_obs = scenario.sar_obs, scenario.ais_obs
        if not sar_obs or not ais_obs:
            continue
        sar_xy, ais_xy, _ = project_observations(sar_obs, ais_obs)
        terms = pairwise_terms(sar_obs, ais_obs, sar_xy, ais_xy, config)
        within = terms["distance_m"] <= negative_radius_m
        cost_matrix = combine_cost(terms, config)

        gt_by_det = _ground_truth_match_map(scenario.ground_truth)
        det_ids = np.array([o.det_id for o in sar_obs])
        track_ids = np.array([o.track_id for o in ais_obs])
        gt_track = np.array([gt_by_det.get(det_id) for det_id in det_ids], dtype=object)
        label_matrix = (gt_track[:, None] == track_ids[None, :]).astype(float)

        rows_i, cols_j = np.where(within)
        costs.append(cost_matrix[rows_i, cols_j])
        labels.append(label_matrix[rows_i, cols_j])

    labels_flat = np.concatenate(labels) if labels else np.array([])
    if len(set(labels_flat.tolist())) < 2:
        return config.confidence_intercept, config.confidence_slope

    x = np.concatenate(costs).reshape(-1, 1)
    y = labels_flat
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
