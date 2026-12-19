"""Prompt 10: re-runs ablations A1 (fixed-radius vs spatiotemporal) and A3
(independent-NN vs global Hungarian assignment) - the two with the
largest previously-measured effects in `scripts/run_ablations.py` - against
the real trained YOLO detector's real output, instead of the simulator's
synthetic detections.

Deliberately uses the 2 real xView3 VALIDATION-split scenes
(`data/validation.csv`), not P7's TEST-split scenes (`data/public.csv`):
only TRAIN and VALIDATION scenes have real downloaded raster imagery in
this repo (`data/raw/{train,validation}/`) - TEST-split scene IDs exist
only as labels, with no imagery to run a real detector against. This is a
necessary, honestly-stated deviation, not a silent one: it means this
script's numbers are not a like-for-like comparison against P7's
TEST-scene ablation numbers, only a comparison of real-vs-simulated
detections on the same (VALIDATION) scenes. Reusing VALIDATION scenes here
doesn't touch CLAUDE.md's "never tune on test" rule - no hyperparameter or
model-selection decision is made from this result, same as how P6b's own
calibration already uses VALIDATION scenes.

AIS stays simulated (no real AIS file exists in this repo - see
PROGRESS.md); only the SAR *detections* are real, matched back onto the
simulator's ground-truth vessel positions via
`marlin.eval.real_detections.build_real_detection_bundle`. Scope
deliberately reduced from P7's full grid (5 presets x 5 seeds x 4
ablations) to 2 ablations x 1 preset x fewer seeds, since each scenario
here also costs one real detector inference pass over a whole scene - slow
on this CPU-only machine - not hidden, stated here and in the report.

Usage:
    python scripts/run_real_detection_ablations.py [config_path]

Verify:
    python scripts/run_real_detection_ablations.py configs/run_real_detection_ablations.yaml
    cat outputs/real_detection_ablations_v1/summary.md
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_ablations import (  # noqa: E402
    ABLATIONS,
    build_variants,
    load_calibrated_config,
    write_markdown_summary,
)

from marlin.data.labels import load_labels_csv  # noqa: E402
from marlin.eval.harness import paired_bootstrap_diff, run_grid  # noqa: E402
from marlin.eval.real_detections import build_real_detection_bundle  # noqa: E402
from marlin.fusion.simulate import PRESETS  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402
from marlin.sar.detect import detect_scene  # noqa: E402

ACQUISITION_TIME = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
REAL_DETECTION_ABLATIONS = [a for a in ABLATIONS if a["label"].startswith(("A1", "A3"))]


def main(config_path: Path) -> None:
    config = RunConfig.from_yaml(config_path)
    p = config.params
    out_dir = config.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    detector_config = RunConfig.from_yaml(Path(p["detector_config_path"]))
    weights_path = p["weights_path_pt"]

    calibrated_config = load_calibrated_config(Path(p["calibration_weights_path"]))
    variants = build_variants(calibrated_config)
    variants_by_name = {v.name: v for v in variants}

    labels = load_labels_csv(Path(p["labels_root"]) / "validation.csv")
    sim_config = PRESETS[p["preset"]]

    scenarios = []
    for scene_id in p["val_scenes"]:
        vessels = labels[(labels["scene_id"] == scene_id) & (labels["is_vessel"])]
        print(f"detecting real vessels in scene {scene_id} (this is the slow step)...")
        real_detections = detect_scene(scene_id, "validation", detector_config, weights_path)
        print(f"  {len(real_detections)} real detections")

        for i in range(p["n_seeds"]):
            seeded_config = dataclasses.replace(sim_config, seed=sim_config.seed * 100 + i)
            bundle = build_real_detection_bundle(
                real_detections, vessels, ACQUISITION_TIME, seeded_config, p["match_gate_m"]
            )
            context = {"scene_id": scene_id, "preset": p["preset"], "seed": i}
            scenarios.append((context, bundle))

    used_variant_names = {name for a in REAL_DETECTION_ABLATIONS for name in (a["a"], a["b"])}
    used_variants = [variants_by_name[name] for name in used_variant_names]

    print("Running real-detection grid (scenes x seeds x variants)...")
    grid_df = run_grid(scenarios, used_variants)
    grid_df.to_csv(out_dir / "results.csv", index=False)

    ablation_rows = []
    for ablation in REAL_DETECTION_ABLATIONS:
        result = paired_bootstrap_diff(
            grid_df, ablation["a"], ablation["b"], "f1", group_cols=["scene_id", "seed"]
        )
        result["label"] = ablation["label"]
        ablation_rows.append(result)

    write_markdown_summary(out_dir, ablation_rows, grid_df)

    print("\n=== Real-detection ablation summary ===")
    print(
        "Real SAR detections (trained YOLO detector), simulated AIS - "
        "scope reduced from P7's full grid, see module docstring.\n"
    )
    for row in ablation_rows:
        sig = "significant" if row["significant"] else "NOT significant"
        print(
            f"{row['label']}: mean(F1 diff)={row['mean_diff']:+.4f}, "
            f"95% CI=[{row['ci_low']:.4f}, {row['ci_high']:.4f}] ({sig})"
        )

    mean_real = grid_df.groupby("variant")["f1"].mean()
    print(f"\nmean F1 by variant (real detections): {mean_real.to_dict()}")
    print(f"\nWrote {out_dir}/{{results.csv, summary.md}}")


if __name__ == "__main__":
    config_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("configs/run_real_detection_ablations.yaml")
    )
    main(config_path)
