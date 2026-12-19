from datetime import UTC, datetime

import numpy as np
import pandas as pd

from marlin.eval.harness import (
    MethodVariant,
    ScenarioBundle,
    build_scenario_bundle,
    paired_bootstrap_diff,
    run_grid,
    run_one,
)
from marlin.fusion.fixed_radius_associator import FixedRadiusAssociator
from marlin.fusion.schemas import FixedRadiusConfig, UncertaintyAwareConfig
from marlin.fusion.simulate import PRESETS, generate_scenario
from marlin.fusion.uncertainty_aware_associator import UncertaintyAwareAssociator

ACQUISITION_TIME = datetime(2024, 1, 1, tzinfo=UTC)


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


def _bundle(preset_name: str = "sparse_easy", seed: int = 0) -> ScenarioBundle:
    vessels = _synthetic_vessels(seed=seed)
    result = generate_scenario(vessels, ACQUISITION_TIME, PRESETS[preset_name])
    return build_scenario_bundle(result)


def test_build_scenario_bundle_has_both_ais_alignments():
    bundle = _bundle()
    assert len(bundle.sar_obs) == len(bundle.ground_truth)
    assert len(bundle.ais_obs_motion) == len(bundle.ais_obs_nearest)


def test_run_one_returns_expected_columns():
    bundle = _bundle()
    variant = MethodVariant(
        name="uncertainty_aware", build=lambda: UncertaintyAwareAssociator(UncertaintyAwareConfig())
    )
    row = run_one(variant, bundle, {"scene_id": "s1", "preset": "sparse_easy", "seed": 0})
    for key in ("precision", "recall", "f1", "wall_time_s", "peak_memory_mb", "variant"):
        assert key in row
    assert row["variant"] == "uncertainty_aware"
    assert row["scene_id"] == "s1"


def test_run_one_uses_nearest_ais_when_flagged():
    bundle = _bundle()
    variant = MethodVariant(
        name="fixed_radius",
        build=lambda: FixedRadiusAssociator(FixedRadiusConfig()),
        uses_nearest_ais=True,
    )
    row = run_one(variant, bundle, {"scene_id": "s1"})
    assert row["n_ais_tracks"] == len(bundle.ais_obs_nearest)


def test_run_grid_produces_one_row_per_scenario_and_variant():
    scenarios = [
        ({"scene_id": "s1", "seed": 0}, _bundle(seed=0)),
        ({"scene_id": "s1", "seed": 1}, _bundle(seed=1)),
    ]
    variants = [
        MethodVariant(
            name="fixed_radius",
            build=lambda: FixedRadiusAssociator(FixedRadiusConfig()),
            uses_nearest_ais=True,
        ),
        MethodVariant(
            name="uncertainty_aware",
            build=lambda: UncertaintyAwareAssociator(UncertaintyAwareConfig()),
        ),
    ]
    df = run_grid(scenarios, variants)
    assert len(df) == 4
    assert set(df["variant"]) == {"fixed_radius", "uncertainty_aware"}


def test_paired_bootstrap_diff_detects_known_constant_difference():
    rows = []
    for seed in range(10):
        rows.append({"seed": seed, "variant": "a", "metric_x": 1.0})
        rows.append({"seed": seed, "variant": "b", "metric_x": 0.5})
    df = pd.DataFrame(rows)

    result = paired_bootstrap_diff(df, "a", "b", "metric_x", group_cols=["seed"])
    assert result["n_pairs"] == 10
    assert result["mean_diff"] == 0.5
    assert result["significant"] is True
    assert result["ci_low"] > 0


def test_paired_bootstrap_diff_not_significant_when_no_real_difference():
    # "a_copy" repeats "a"'s exact values, so the true paired difference is
    # identically 0 for every pair - deterministic, not flaky.
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(30):
        value = float(rng.normal(0, 1))
        rows.append({"seed": seed, "variant": "a", "metric_x": value})
        rows.append({"seed": seed, "variant": "a_copy", "metric_x": value})
    df = pd.DataFrame(rows)

    result = paired_bootstrap_diff(df, "a", "a_copy", "metric_x", group_cols=["seed"])
    assert result["mean_diff"] == 0.0
    assert result["ci_low"] <= 0 <= result["ci_high"]
    assert result["significant"] is False


def test_paired_bootstrap_diff_handles_no_common_pairs():
    df = pd.DataFrame(
        [
            {"seed": 0, "variant": "a", "metric_x": 1.0},
            {"seed": 1, "variant": "b", "metric_x": 1.0},
        ]
    )
    result = paired_bootstrap_diff(df, "a", "b", "metric_x", group_cols=["seed"])
    assert result["n_pairs"] == 0
    assert result["significant"] is False
