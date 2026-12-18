"""Runs all SAR-AIS scenario simulator presets against the real xView3
labels and prints/saves a summary table. This is a SIMULATION-BASED
BENCHMARK, not real-AIS validation — see marlin.fusion.simulate's module
docstring.

Usage:
    python scripts/run_simulation_presets.py [labels_root] [out_dir]

Verify:
    python scripts/run_simulation_presets.py data outputs/sim
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from marlin.data.labels import load_labels_csv  # noqa: E402
from marlin.fusion.simulate import PRESETS, run_preset  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402

DEFAULT_LABELS_ROOT = Path("data")
DEFAULT_OUT_DIR = Path("outputs/sim")
# train.csv ships the full official xView3 training split's labels, which
# covers far more scenes than the "tiny set" imagery we actually downloaded
# (see configs/oracle_detections.yaml). The simulator's input is explicitly
# "a scene's ground-truth vessels" (singular) - restrict to one real scene
# we actually have, not the whole label file.
DETECTOR_CONFIG_PATH = Path("configs/oracle_detections.yaml")


def main(labels_root: Path, out_dir: Path) -> None:
    labels = load_labels_csv(labels_root / "train.csv")
    detector_config = RunConfig.from_yaml(DETECTOR_CONFIG_PATH)
    scene_id = detector_config.params["train_scenes"][0]

    scene_labels = labels[labels["scene_id"] == scene_id]
    vessels = scene_labels[scene_labels["is_vessel"] == True]  # noqa: E712
    # No real acquisition timestamp exists for these scenes (see
    # PROGRESS.md); use a fixed placeholder so every preset is comparable.
    acquisition_time = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

    rows = []
    for preset_name in PRESETS:
        summary = run_preset(preset_name, vessels, acquisition_time, out_dir)
        rows.append(summary)

    header = (
        f"{'preset':<20} {'n_det':>7} {'n_ais':>7} {'n_match':>8} "
        f"{'n_unmatch':>10} {'median_nn_m':>12}"
    )
    print(header)
    print("-" * len(header))
    for preset_name, row in zip(PRESETS, rows, strict=True):
        nn = row["median_nn_distance_m"]
        nn_str = f"{nn:.1f}" if nn is not None else "n/a"
        print(
            f"{preset_name:<20} {row['n_detections']:>7} {row['n_ais_tracks']:>7} "
            f"{row['n_true_matches']:>8} {row['n_true_unmatched']:>10} {nn_str:>12}"
        )


if __name__ == "__main__":
    labels_root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LABELS_ROOT
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT_DIR
    main(labels_root, out_dir)
