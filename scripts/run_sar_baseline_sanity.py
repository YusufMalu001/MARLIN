"""Runs the CFAR baseline detector against one synthetic scene and writes a
real result to outputs/<run_id>/ — a sanity check that marlin.data + marlin.sar
actually work together end to end, not a claim about real xView3 performance
(there is no real scene on this machine; see
scripts/download_xview3_subset.md).

Usage:
    python scripts/run_sar_baseline_sanity.py [config_path]

Verify:
    python scripts/run_sar_baseline_sanity.py configs/sar_baseline_synthetic_sanity.yaml
    cat outputs/sar_baseline_synthetic_sanity/metrics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from marlin.data.scene import XView3Scene  # noqa: E402
from marlin.data.synthetic import generate_synthetic_scene  # noqa: E402
from marlin.data.tiling import generate_tile_grid  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402
from marlin.sar.detector import detect_in_scene  # noqa: E402
from marlin.sar.metrics import match_detections_to_labels  # noqa: E402
from marlin.sar.schemas import CFARConfig, NMSConfig  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/sar_baseline_synthetic_sanity.yaml")


def main(config_path: Path) -> None:
    config = RunConfig.from_yaml(config_path)
    p = config.params
    out_dir = config.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    scratch_scene_dir = out_dir / "_scene"
    labels = generate_synthetic_scene(
        scratch_scene_dir,
        config.run_id,
        height=p["scene_height"],
        width=p["scene_width"],
        n_vessels=p["n_vessels"],
        seed=config.seed,
        vessel_signal_db=p["vessel_signal_db"],
    )
    scene = XView3Scene.open(scratch_scene_dir, config.run_id)
    tiles = generate_tile_grid(
        scene.height, scene.width, tile_size=p["tile_size"], overlap=p["overlap"]
    )

    detections = detect_in_scene(
        scene,
        tiles,
        cfar_config=CFARConfig(threshold_factor=p["threshold_factor"]),
        nms_config=NMSConfig(min_distance_px=p["nms_min_distance_px"]),
    )
    result = match_detections_to_labels(
        detections, labels, max_distance_px=p["match_max_distance_px"]
    )

    labels.to_csv(out_dir / "labels.csv", index=False)
    detections_df_rows = [d.model_dump() for d in detections]
    (out_dir / "detections.json").write_text(json.dumps(detections_df_rows, indent=2))
    metrics = {
        "n_detections": result.n_detections,
        "n_labels": result.n_labels,
        "n_matched": result.n_matched,
        "precision": result.precision,
        "recall": result.recall,
        "f1": result.f1,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out_dir / "config_used.yaml").open("w") as f:
        yaml.safe_dump(config.model_dump(), f, sort_keys=True)

    print(f"wrote {out_dir}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    main(path)
