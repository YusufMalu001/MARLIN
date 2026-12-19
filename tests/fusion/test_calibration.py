from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from marlin.fusion.calibration import (
    build_labeled_pairs,
    calibrate_weights,
    fit_confidence_calibration,
    fit_weights,
    scenario_observations_from_result,
    sweep_unmatched_threshold,
)
from marlin.fusion.schemas import UncertaintyAwareConfig
from marlin.fusion.simulate import PRESETS, SimulationConfig, generate_scenario

ACQUISITION_TIME = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)


def _synthetic_vessels(n: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "scene_id": ["test_scene"] * n,
            "detect_lon": 4.0 + rng.uniform(-0.1, 0.1, n),
            "detect_lat": 6.5 + rng.uniform(-0.1, 0.1, n),
            "vessel_length_m": rng.uniform(10.0, 150.0, n),
        }
    )


def _scenario(preset_name: str, n: int = 20, seed: int = 0):
    vessels = _synthetic_vessels(n=n, seed=seed)
    result = generate_scenario(vessels, ACQUISITION_TIME, PRESETS[preset_name])
    return scenario_observations_from_result(result)


def test_scenario_observations_from_result_has_matching_sizes():
    scenario = _scenario("sparse_easy")
    assert len(scenario.sar_obs) == len(scenario.ground_truth)
    assert len(scenario.ais_obs) > 0


def test_build_labeled_pairs_has_both_classes_and_real_positives():
    scenario = _scenario("dense_easy", n=15)
    pairs = build_labeled_pairs(scenario, UncertaintyAwareConfig(), negative_radius_m=20_000.0)

    assert not pairs.empty
    assert set(pairs["label"].unique()) <= {0.0, 1.0}
    assert pairs["label"].sum() > 0  # at least some true matches present


def test_fit_weights_produces_normalized_positive_weights():
    scenario = _scenario("dense_hard", n=25)
    pairs = build_labeled_pairs(scenario, UncertaintyAwareConfig(), negative_radius_m=20_000.0)

    weights = fit_weights(pairs)

    assert set(weights) == {"w_distance", "w_time", "w_velocity", "w_class"}
    assert all(w > 0 for w in weights.values())
    assert sum(weights.values()) == pytest.approx(1.0)


def test_fit_weights_raises_on_single_class_labels():
    pairs = pd.DataFrame(
        {"d": [1.0, 2.0], "t": [0.1, 0.2], "v": [0.0, 0.0], "c": [0.0, 0.0],
         "v_avail": [0.0, 0.0], "c_avail": [0.0, 0.0], "label": [0.0, 0.0]}
    )
    with pytest.raises(ValueError, match="not enough labeled pairs"):
        fit_weights(pairs)


def test_sweep_unmatched_threshold_picks_a_candidate_and_reports_metrics():
    scenarios = [_scenario("sparse_easy", n=15, seed=s) for s in range(3)]
    config = UncertaintyAwareConfig()

    best_threshold, metrics = sweep_unmatched_threshold(
        scenarios, config, candidate_thresholds=(1.0, 5.0, 10.0)
    )

    assert best_threshold in (1.0, 5.0, 10.0)
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0


def test_fit_confidence_calibration_falls_back_when_single_class():
    config = UncertaintyAwareConfig()
    # a scenario with no AIS tracks at all -> every pair label would be
    # absent entirely (no pairs built) -> not enough label variety
    scenario = _scenario("sparse_easy", n=5)
    scenario.ais_obs = []  # force zero candidates

    intercept, slope = fit_confidence_calibration([scenario], config)

    assert intercept == config.confidence_intercept
    assert slope == config.confidence_slope


def test_calibrate_weights_end_to_end_on_small_fixtures():
    train_scenarios = [_scenario("dense_easy", n=20, seed=s) for s in range(2)]
    val_scenarios = [_scenario("sparse_easy", n=15, seed=s + 100) for s in range(2)]

    report = calibrate_weights(train_scenarios, val_scenarios)

    assert set(report["weights"]) == {"w_distance", "w_time", "w_velocity", "w_class"}
    assert sum(report["weights"].values()) == pytest.approx(1.0)
    assert report["unmatched_cost_threshold"] > 0
    assert "f1" in report["validation_metrics"]
    assert report["n_train_pairs"] > 0
    assert report["n_train_positive_pairs"] > 0


def test_calibrate_weights_uses_distinct_seeds_for_diverse_scenarios():
    # sanity: SimulationConfig's seed really does vary scenario content,
    # so train/val scenarios built from different presets/seeds aren't
    # accidentally identical fixtures.
    a = generate_scenario(_synthetic_vessels(), ACQUISITION_TIME, SimulationConfig(seed=1))
    b = generate_scenario(_synthetic_vessels(), ACQUISITION_TIME, SimulationConfig(seed=2))
    assert not a.ais_messages.equals(b.ais_messages)
