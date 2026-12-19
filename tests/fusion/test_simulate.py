from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from marlin.data.observations import sar_observations_from_detections
from marlin.fusion.simulate import (
    PRESETS,
    SimulationConfig,
    generate_scenario,
    median_nn_distance_m,
    summarize,
)

ACQUISITION_TIME = datetime(2024, 1, 1, 12, 0, 0)


def _synthetic_vessels(n: int = 10, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "scene_id": ["test_scene"] * n,
            "detect_lon": 4.0 + rng.uniform(-0.05, 0.05, n),
            "detect_lat": 6.5 + rng.uniform(-0.05, 0.05, n),
            "vessel_length_m": rng.uniform(10.0, 150.0, n),
        }
    )


@pytest.mark.parametrize("preset_name", list(PRESETS))
def test_all_presets_generate_without_error(preset_name):
    vessels = _synthetic_vessels(n=8)
    result = generate_scenario(vessels, ACQUISITION_TIME, PRESETS[preset_name])
    summary = summarize(result)
    assert summary["n_detections"] > 0
    assert set(result.ground_truth["det_id"]) <= set(result.detections["det_id"])


def test_ground_truth_links_are_one_to_one():
    vessels = _synthetic_vessels(n=20)
    config = SimulationConfig(seed=0, ais_equipped_fraction=0.7)
    result = generate_scenario(vessels, ACQUISITION_TIME, config)

    assert result.ground_truth["det_id"].is_unique
    matched = result.ground_truth[result.ground_truth["mmsi"].notna()]
    assert matched["mmsi"].is_unique


def test_ground_truth_reason_is_valid_for_unmatched_rows():
    vessels = _synthetic_vessels(n=20)
    config = SimulationConfig(seed=0, ais_equipped_fraction=0.5, sar_false_positive_rate=0.5)
    result = generate_scenario(vessels, ACQUISITION_TIME, config)

    unmatched = result.ground_truth[result.ground_truth["mmsi"].isna()]
    assert set(unmatched["reason"]) <= {"no_ais_available", "non_vessel"}
    matched = result.ground_truth[result.ground_truth["mmsi"].notna()]
    assert matched["reason"].isna().all()


def test_density_multiplier_decreases_median_nn_distance():
    vessels = _synthetic_vessels(n=15)
    sparse_config = SimulationConfig(seed=0, vessel_density_multiplier=1.0)
    dense_config = SimulationConfig(
        seed=0, vessel_density_multiplier=4.0, density_cluster_radius_m=50.0
    )

    sparse_result = generate_scenario(vessels, ACQUISITION_TIME, sparse_config)
    dense_result = generate_scenario(vessels, ACQUISITION_TIME, dense_config)

    sparse_nn = median_nn_distance_m(sparse_result.detections)
    dense_nn = median_nn_distance_m(dense_result.detections)
    assert dense_nn < sparse_nn


def test_ais_equipped_fraction_controls_track_count():
    vessels = _synthetic_vessels(n=50)
    high_config = SimulationConfig(seed=0, ais_equipped_fraction=0.95)
    low_config = SimulationConfig(seed=0, ais_equipped_fraction=0.1)

    high_result = generate_scenario(vessels, ACQUISITION_TIME, high_config)
    low_result = generate_scenario(vessels, ACQUISITION_TIME, low_config)

    high_tracks = high_result.ais_messages["mmsi"].nunique()
    low_tracks = low_result.ais_messages["mmsi"].nunique()
    assert high_tracks > low_tracks


def test_ais_only_fraction_adds_tracks_with_no_detection():
    vessels = _synthetic_vessels(n=20)
    config = SimulationConfig(seed=0, ais_equipped_fraction=1.0, ais_only_fraction=0.5)
    result = generate_scenario(vessels, ACQUISITION_TIME, config)

    n_det_backed_tracks = result.ground_truth["mmsi"].notna().sum()
    n_total_tracks = result.ais_messages["mmsi"].nunique()
    assert n_total_tracks > n_det_backed_tracks


def test_determinism_under_seed():
    vessels = _synthetic_vessels(n=15)
    config = SimulationConfig(seed=42)

    result_a = generate_scenario(vessels, ACQUISITION_TIME, config)
    result_b = generate_scenario(vessels, ACQUISITION_TIME, config)

    pd.testing.assert_frame_equal(result_a.detections, result_b.detections)
    pd.testing.assert_frame_equal(result_a.ground_truth, result_b.ground_truth)
    pd.testing.assert_frame_equal(result_a.ais_messages, result_b.ais_messages)


def test_median_nn_distance_none_for_fewer_than_two_detections():
    single = pd.DataFrame({"lat": [1.0], "lon": [1.0]})
    assert median_nn_distance_m(single) is None
    empty = pd.DataFrame({"lat": [], "lon": []})
    assert median_nn_distance_m(empty) is None


def test_write_scenario_round_trips(tmp_path):
    from marlin.fusion.simulate import write_scenario

    vessels = _synthetic_vessels(n=5)
    result = generate_scenario(vessels, ACQUISITION_TIME, PRESETS["sparse_easy"])
    write_scenario(result, tmp_path / "scenario")

    assert (tmp_path / "scenario" / "detections.parquet").exists()
    assert (tmp_path / "scenario" / "ais.parquet").exists()
    assert (tmp_path / "scenario" / "ground_truth.csv").exists()
    assert (tmp_path / "scenario" / "config.yaml").exists()

    reloaded_detections = pd.read_parquet(tmp_path / "scenario" / "detections.parquet")
    assert len(reloaded_detections) == len(result.detections)


def test_detections_match_real_detections_file_schema():
    """Simulated detections must carry pos_uncertainty_m/acquisition_time/
    est_length_m, the same columns a real detections file has, so they flow
    through sar_observations_from_detections unmodified - this is what lets
    module C's Associator framework be calibrated/tested against the
    simulator without a separate adapter."""
    vessels = _synthetic_vessels(n=5)
    result = generate_scenario(vessels, ACQUISITION_TIME, PRESETS["sparse_easy"])

    for column in ("pos_uncertainty_m", "acquisition_time", "est_length_m"):
        assert column in result.detections.columns

    observations = sar_observations_from_detections(result.detections)
    assert len(observations) == len(result.detections)
    assert all(o.sigma_m == PRESETS["sparse_easy"].sar_sigma_m for o in observations)
    assert all(o.time is not None for o in observations)
