"""Prompt 7: evaluation harness + ablations A1-A4, plus F1-vs-density and
F1-vs-time-offset sweeps, over real xView3 TEST-split scenes
(data/public.csv). SIMULATION-BASED - see marlin.fusion.simulate's and
marlin.eval.figures' own caveats.

Usage:
    python scripts/run_ablations.py [config_path]

Verify:
    python scripts/run_ablations.py configs/run_ablations.yaml
    cat outputs/eval/ablations_v1/summary.md
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from marlin.data.labels import load_labels_csv  # noqa: E402
from marlin.eval.figures import (  # noqa: E402
    plot_ablation_bars,
    plot_metric_vs_sweep,
    plot_reliability_diagram,
)
from marlin.eval.harness import (  # noqa: E402
    MethodVariant,
    build_scenario_bundle,
    paired_bootstrap_diff,
    run_grid,
)
from marlin.eval.metrics import expected_calibration_error, reliability_bins  # noqa: E402
from marlin.fusion.fixed_radius_associator import FixedRadiusAssociator  # noqa: E402
from marlin.fusion.schemas import (  # noqa: E402
    AssociationOutput,
    FixedRadiusConfig,
    SpatioTemporalConfig,
    UncertaintyAwareConfig,
)
from marlin.fusion.simulate import PRESETS, generate_scenario  # noqa: E402
from marlin.fusion.spatiotemporal_associator import SpatioTemporalAssociator  # noqa: E402
from marlin.fusion.uncertainty_aware_associator import UncertaintyAwareAssociator  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402

ACQUISITION_TIME = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

ABLATIONS = [
    {"label": "A1: fixed-radius vs spatiotemporal", "a": "fixed_radius", "b": "spatiotemporal"},
    {
        "label": "A2: spatial-only vs spatiotemporal",
        "a": "spatiotemporal_spatial_only",
        "b": "spatiotemporal",
    },
    {
        "label": "A3: independent-NN vs global assignment",
        "a": "spatiotemporal",
        "b": "uncertainty_aware_no_uncertainty",
    },
    {
        "label": "A4: without vs with uncertainty",
        "a": "uncertainty_aware_no_uncertainty",
        "b": "uncertainty_aware",
    },
]


def load_calibrated_config(weights_path: Path) -> UncertaintyAwareConfig:
    with weights_path.open() as f:
        report = yaml.safe_load(f)
    return UncertaintyAwareConfig(
        **report["weights"],
        unmatched_cost_threshold=report["unmatched_cost_threshold"],
        confidence_intercept=report["confidence_intercept"],
        confidence_slope=report["confidence_slope"],
    )


def build_variants(calibrated_config: UncertaintyAwareConfig) -> list[MethodVariant]:
    no_uncertainty_config = calibrated_config.model_copy(update={"use_uncertainty": False})
    return [
        MethodVariant(
            "fixed_radius",
            lambda: FixedRadiusAssociator(FixedRadiusConfig()),
            uses_nearest_ais=True,
        ),
        MethodVariant(
            "spatiotemporal",
            lambda: SpatioTemporalAssociator(SpatioTemporalConfig(spatial_only=False)),
        ),
        MethodVariant(
            "spatiotemporal_spatial_only",
            lambda: SpatioTemporalAssociator(SpatioTemporalConfig(spatial_only=True)),
        ),
        MethodVariant(
            "uncertainty_aware", lambda: UncertaintyAwareAssociator(calibrated_config)
        ),
        MethodVariant(
            "uncertainty_aware_no_uncertainty",
            lambda: UncertaintyAwareAssociator(no_uncertainty_config),
        ),
    ]


def build_test_vessels(labels_root: Path, test_scenes: list[str]) -> dict[str, pd.DataFrame]:
    labels = load_labels_csv(labels_root / "public.csv")
    vessels_by_scene = {}
    for scene_id in test_scenes:
        scene_labels = labels[labels["scene_id"] == scene_id]
        vessels_by_scene[scene_id] = scene_labels[scene_labels["is_vessel"] == True]  # noqa: E712
    return vessels_by_scene


def run_main_grid(
    vessels_by_scene: dict[str, pd.DataFrame], presets: list[str], n_seeds: int, variants
) -> pd.DataFrame:
    scenarios = []
    for scene_id, vessels in vessels_by_scene.items():
        for preset_name in presets:
            base_config = PRESETS[preset_name]
            is_dense = base_config.vessel_density_multiplier > 1.0
            for i in range(n_seeds):
                config = dataclasses.replace(base_config, seed=base_config.seed * 100 + i)
                result = generate_scenario(vessels, ACQUISITION_TIME, config)
                bundle = build_scenario_bundle(result)
                context = {
                    "scene_id": scene_id,
                    "preset": preset_name,
                    "density_tag": "dense" if is_dense else "sparse",
                    "seed": i,
                }
                scenarios.append((context, bundle))
    return run_grid(scenarios, variants)


def run_sweep(
    vessels_by_scene: dict[str, pd.DataFrame],
    n_seeds: int,
    sweep_field: str,
    sweep_values: list[float],
    variant: MethodVariant,
) -> pd.DataFrame:
    baseline = PRESETS["sparse_easy"]
    scenarios = []
    for scene_id, vessels in vessels_by_scene.items():
        for value in sweep_values:
            config = dataclasses.replace(baseline, **{sweep_field: value})
            for i in range(n_seeds):
                seeded_config = dataclasses.replace(config, seed=config.seed * 1000 + i)
                result = generate_scenario(vessels, ACQUISITION_TIME, seeded_config)
                bundle = build_scenario_bundle(result)
                context = {"scene_id": scene_id, sweep_field: value, "seed": i}
                scenarios.append((context, bundle))
    return run_grid(scenarios, [variant])


def write_markdown_summary(
    out_dir: Path, ablation_rows: list[dict], grid_df: pd.DataFrame
) -> None:
    lines = ["# Ablation results (SIMULATION-BASED)\n"]
    lines.append(
        "Simulated AIS over real SAR ground-truth vessels "
        "(marlin.fusion.simulate) - not real-world validated performance.\n"
    )
    lines.append("## Ablations A1-A4 (mean F1 difference, 95% bootstrap CI)\n")
    lines.append("| Ablation | A | B | mean(A-B) | 95% CI | significant | winner |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in ablation_rows:
        winner = (
            row["variant_a"]
            if row["mean_diff"] > 0
            else row["variant_b"]
            if row["mean_diff"] < 0
            else "tie"
        )
        flag = "" if row["significant"] else " (not significant)"
        lines.append(
            f"| {row['label']} | {row['variant_a']} | {row['variant_b']} | "
            f"{row['mean_diff']:.4f} | [{row['ci_low']:.4f}, {row['ci_high']:.4f}] | "
            f"{row['significant']} | {winner}{flag} |"
        )

    lines.append("\n## Per-variant mean metrics (pooled over all scenes/presets/seeds)\n")
    summary_cols = ["precision", "recall", "f1", "assignment_accuracy", "many_to_one_violations"]
    summary = grid_df.groupby("variant")[summary_cols].mean().reset_index()
    lines.append("| variant | " + " | ".join(summary_cols) + " |")
    lines.append("|---|" + "---|" * len(summary_cols))
    for _, row in summary.iterrows():
        values = " | ".join(f"{row[col]:.4f}" for col in summary_cols)
        lines.append(f"| {row['variant']} | {values} |")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main(config_path: Path) -> None:
    config = RunConfig.from_yaml(config_path)
    p = config.params
    out_dir = config.output_dir()
    figures_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    calibrated_config = load_calibrated_config(Path(p["weights_path"]))
    variants = build_variants(calibrated_config)
    vessels_by_scene = build_test_vessels(Path(p["labels_root"]), p["test_scenes"])

    print("Running main grid (scenes x presets x seeds x variants)...")
    grid_df = run_main_grid(vessels_by_scene, p["presets"], p["n_seeds"], variants)
    grid_df.to_csv(out_dir / "results.csv", index=False)
    grid_df.to_json(out_dir / "results.json", orient="records", indent=2)

    print("Computing ablations A1-A4...")
    ablation_rows = []
    for ablation in ABLATIONS:
        result = paired_bootstrap_diff(
            grid_df, ablation["a"], ablation["b"], "f1", group_cols=["scene_id", "preset", "seed"]
        )
        result["label"] = ablation["label"]
        ablation_rows.append(result)

    uncertainty_variant = next(v for v in variants if v.name == "uncertainty_aware")

    print("Running density sweep...")
    density_df = run_sweep(
        vessels_by_scene,
        p["n_seeds"],
        "vessel_density_multiplier",
        p["density_sweep_values"],
        uncertainty_variant,
    )
    density_df.to_csv(out_dir / "density_sweep.csv", index=False)

    print("Running time-offset sweep...")
    time_offset_df = run_sweep(
        vessels_by_scene,
        p["n_seeds"],
        "timing_offset_s_sigma",
        p["time_offset_sweep_values_s"],
        uncertainty_variant,
    )
    time_offset_df.to_csv(out_dir / "time_offset_sweep.csv", index=False)

    plot_metric_vs_sweep(
        density_df,
        "vessel_density_multiplier",
        "f1",
        figures_dir / "f1_vs_density.png",
        "Association F1 vs vessel density multiplier",
        "vessel density multiplier",
    )
    plot_metric_vs_sweep(
        time_offset_df,
        "timing_offset_s_sigma",
        "f1",
        figures_dir / "f1_vs_time_offset.png",
        "Association F1 vs AIS timing-offset noise",
        "timing offset std dev (s)",
    )
    plot_ablation_bars(ablation_rows, figures_dir / "ablation_bars.png")

    print("Recomputing a pooled reliability diagram for uncertainty_aware...")
    pooled_matches = []
    pooled_gt = []
    for vessels in vessels_by_scene.values():
        for preset_name in p["presets"]:
            base_config = PRESETS[preset_name]
            for i in range(p["n_seeds"]):
                config = dataclasses.replace(base_config, seed=base_config.seed * 100 + i)
                result = generate_scenario(vessels, ACQUISITION_TIME, config)
                bundle = build_scenario_bundle(result)
                output = UncertaintyAwareAssociator(calibrated_config).associate(
                    bundle.sar_obs, bundle.ais_obs_motion
                )
                pooled_matches.extend(output.matches)
                pooled_gt.append(bundle.ground_truth)
    pooled_output = AssociationOutput(
        matches=pooled_matches,
        unmatched_detections=[],
        unmatched_tracks=[],
        cost_matrix=np.zeros((0, 0)),
        det_ids=[],
        track_ids=[],
    )
    pooled_ground_truth = pd.concat(pooled_gt, ignore_index=True)
    bins = reliability_bins(pooled_output, pooled_ground_truth)
    ece = expected_calibration_error(bins)
    plot_reliability_diagram(
        bins, ece, figures_dir / "reliability_diagram.png", "uncertainty_aware confidence"
    )

    write_markdown_summary(out_dir, ablation_rows, grid_df)

    print("\n=== Ablation summary (SIMULATION-BASED) ===")
    for row in ablation_rows:
        winner = (
            row["variant_a"]
            if row["mean_diff"] > 0
            else row["variant_b"]
            if row["mean_diff"] < 0
            else "tie"
        )
        sig = "significant" if row["significant"] else "NOT significant"
        print(
            f"{row['label']}: mean(F1 diff)={row['mean_diff']:+.4f}, "
            f"95% CI=[{row['ci_low']:.4f}, {row['ci_high']:.4f}] ({sig}); "
            f"winner: {winner}"
        )
        # mean_diff = variant_a (baseline) - variant_b (the proposed/more
        # complex method in every A1-A4 pairing above) - so the proposed
        # method wins when mean_diff < 0. Flag when it does NOT win, or
        # when it wins but not significantly.
        if row["mean_diff"] >= 0 or not row["significant"]:
            print(
                f"  FLAG: the proposed/more-complex method ({row['variant_b']}) "
                f"did not clearly beat {row['variant_a']} here."
            )
    print(f"\nWrote {out_dir}/{{results.csv, results.json, summary.md}} and figures/*.png")


if __name__ == "__main__":
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("configs/run_ablations.yaml")
    main(config_path)
