"""Calibrates Method 3 (`UncertaintyAwareAssociator`)'s cost weights,
unmatched-cost threshold, and confidence calibration against simulated
SAR-AIS scenarios built over the real xView3 train/validation scenes - see
`src/marlin/fusion/calibration.py`'s module docstring for the method, and
`marlin.fusion.simulate`'s for why this is a SIMULATION-BASED calibration,
not real-AIS validation.

Writes `configs/weights.yaml` (the weights + the calibration report
together, since both are needed to trust the number) and a copy of the
report plus this run's config under `outputs/<run_id>/`, per CLAUDE.md's
experiment-discipline rule that every run's outputs must be reproducible
from its config alone.

Usage:
    python scripts/calibrate_fusion_weights.py [config_path]

Verify:
    python scripts/calibrate_fusion_weights.py configs/calibrate_fusion_weights.yaml
    cat configs/weights.yaml
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from marlin.data.labels import load_labels_csv  # noqa: E402
from marlin.fusion.calibration import (  # noqa: E402
    ScenarioObservations,
    calibrate_weights,
    scenario_observations_from_result,
)
from marlin.fusion.simulate import PRESETS, generate_scenario  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/calibrate_fusion_weights.yaml")
# No real acquisition timestamp exists for these scenes (see PROGRESS.md);
# a fixed placeholder, same one run_simulation_presets.py uses, so every
# scene/preset combination is comparable.
ACQUISITION_TIME = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)


def _scenarios_for_scenes(
    labels: pd.DataFrame,
    scene_ids: list[str],
    preset_names: list[str],
) -> list[ScenarioObservations]:
    scenarios = []
    for scene_id in scene_ids:
        scene_labels = labels[labels["scene_id"] == scene_id]
        vessels = scene_labels[scene_labels["is_vessel"] == True]  # noqa: E712
        for preset_name in preset_names:
            result = generate_scenario(vessels, ACQUISITION_TIME, PRESETS[preset_name])
            scenarios.append(scenario_observations_from_result(result))
    return scenarios


def main(config_path: Path) -> None:
    config = RunConfig.from_yaml(config_path)
    p = config.params
    labels_root = Path(p["labels_root"])

    train_labels = load_labels_csv(labels_root / "train.csv")
    val_labels = load_labels_csv(labels_root / "validation.csv")

    train_scenarios = _scenarios_for_scenes(train_labels, p["train_scenes"], p["presets"])
    val_scenarios = _scenarios_for_scenes(val_labels, p["val_scenes"], p["presets"])

    report = calibrate_weights(
        train_scenarios,
        val_scenarios,
        negative_radius_m=p["negative_radius_m"],
        threshold_candidates=tuple(p["threshold_candidates"]),
    )
    report["calibrated_at"] = datetime.now(tz=UTC).isoformat()
    report["train_scenes"] = p["train_scenes"]
    report["val_scenes"] = p["val_scenes"]
    report["presets_used"] = p["presets"]
    report["note"] = (
        "SIMULATION-BASED calibration: simulated AIS over real SAR ground-truth "
        "vessels (marlin.fusion.simulate), not real AIS. Validation metrics here "
        "are not real-world validated association performance."
    )

    weights_path = Path(p["weights_output_path"])
    with weights_path.open("w") as f:
        yaml.safe_dump(report, f, sort_keys=False)
    print(f"wrote {weights_path}")

    out_dir = config.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "calibration_report.json").open("w") as f:
        json.dump(report, f, indent=2)
    shutil.copy(config_path, out_dir / "config.yaml")
    print(f"wrote {out_dir / 'calibration_report.json'}")

    print(f"weights: {report['weights']}")
    print(f"unmatched_cost_threshold: {report['unmatched_cost_threshold']}")
    print(f"validation metrics: {report['validation_metrics']}")


if __name__ == "__main__":
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    main(config_path)
