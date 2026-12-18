"""Evaluates the YOLO detector against the real, OFFICIAL validation scenes,
using the xView3-style *approximation* metric in `marlin.sar.metrics_xview3`
(explicitly not the real xView3 scorer - see that module's docstring).

Usage:
    python scripts/evaluate_detector.py [config_path] [weights_path]

Verify:
    python scripts/evaluate_detector.py
    cat outputs/detector_yolo_v1/metrics.json
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from marlin.data.labels import load_labels_csv  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402
from marlin.sar.metrics_xview3 import evaluate_xview3_style  # noqa: E402
from marlin.sar.schemas import SARDetection  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_scene import detect_scene, resolve_weights_path  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/detector_yolo.yaml")


def main(config_path: Path, weights_path: str | None) -> None:
    config = RunConfig.from_yaml(config_path)
    p = config.params
    weights_path = weights_path or resolve_weights_path(config)

    val_labels = load_labels_csv(Path(p["labels_root"]) / "validation.csv")

    all_detections: list[SARDetection] = []
    for scene_id in p["val_scenes"]:
        all_detections.extend(detect_scene(scene_id, "validation", config, weights_path))

    scene_labels = val_labels[val_labels["scene_id"].isin(p["val_scenes"])]
    # Only score against real, confirmed vessel labels, never ambiguous/NaN
    # is_vessel rows - consistent with marlin.data.density's rule for what
    # counts as a real vessel.
    scene_labels = scene_labels[scene_labels["is_vessel"] == True]  # noqa: E712

    result = evaluate_xview3_style(
        all_detections,
        scene_labels,
        confidence_grid=p["confidence_grid"],
        match_max_distance_m=p["match_max_distance_m"],
    )

    metrics = {
        "scorer": result.scorer,
        "scorer_differences": result.scorer_differences,
        "match_max_distance_m": result.match_max_distance_m,
        "n_labels": result.n_labels,
        "n_detections_total": len(all_detections),
        "weights_path": weights_path,
        "val_scenes": p["val_scenes"],
        "average_precision": result.average_precision,
        "thresholds": [asdict(t) for t in result.thresholds],
    }

    out_dir = config.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out_dir / "config_used.yaml").open("w") as f:
        yaml.safe_dump(config.model_dump(), f, sort_keys=True)

    print(f"wrote {out_dir / 'metrics.json'}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    args = sys.argv[1:]
    config_path_arg = Path(args[0]) if args else DEFAULT_CONFIG_PATH
    weights_path_arg = args[1] if len(args) > 1 else None
    main(config_path_arg, weights_path_arg)
