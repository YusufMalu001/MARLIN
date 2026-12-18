"""Builds a tiled YOLO dataset (images + labels) from real xView3-SAR scenes.

Every labelled tile is kept; background-only tiles (no vessel in them) are
kept at `background_tile_sample_rate` so YOLO sees real negatives without the
dataset being dominated by empty ocean (most tiles have no label at all).

Usage:
    python scripts/build_yolo_dataset.py [config_path]

Verify:
    python scripts/build_yolo_dataset.py configs/detector_yolo.yaml
    find outputs/detector/dataset/images -name '*.png' | wc -l
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from marlin.data.labels import labels_for_scene, load_labels_csv  # noqa: E402
from marlin.data.scene import XView3Scene  # noqa: E402
from marlin.data.schemas import YoloConversionConfig  # noqa: E402
from marlin.data.tiling import generate_tile_grid, read_tile  # noqa: E402
from marlin.data.yolo import (  # noqa: E402
    convert_tile_labels,
    labels_in_tile,
    write_tile_image,
    write_tile_yolo,
)
from marlin.pipeline.config import RunConfig  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/detector_yolo.yaml")


def _build_split(
    *,
    split_name: str,
    scene_ids: list[str],
    data_root: Path,
    labels: pd.DataFrame,
    dataset_dir: Path,
    tile_size: int,
    overlap: float,
    background_tile_sample_rate: float,
    min_box_size_px: float,
    rng: random.Random,
) -> dict[str, int]:
    images_dir = dataset_dir / "images" / split_name
    labels_dir = dataset_dir / "labels" / split_name
    yolo_config = YoloConversionConfig(min_box_size_px=min_box_size_px)

    n_labelled_tiles = 0
    n_background_tiles = 0
    n_label_rows = 0

    for scene_id in scene_ids:
        scene = XView3Scene.open(data_root, scene_id)
        scene_labels = labels_for_scene(labels, scene_id)
        tiles = generate_tile_grid(scene.height, scene.width, tile_size=tile_size, overlap=overlap)

        for tile in tiles:
            tile_labels = labels_in_tile(scene_labels, tile)
            is_background = len(tile_labels) == 0
            if is_background and rng.random() >= background_tile_sample_rate:
                continue

            vv = read_tile(scene, "VV", tile).astype(np.float32)
            vh = read_tile(scene, "VH", tile).astype(np.float32)

            yolo_lines, sidecar = convert_tile_labels(
                tile_labels, tile, scene.pixel_size_m, yolo_config
            )
            tile_stem = Path(f"{scene_id}_{tile.tile_id}")

            write_tile_image(vv, vh, images_dir / tile_stem)
            write_tile_yolo(yolo_lines, sidecar, labels_dir / tile_stem)

            if is_background:
                n_background_tiles += 1
            else:
                n_labelled_tiles += 1
                n_label_rows += len(yolo_lines)

    return {
        "labelled_tiles": n_labelled_tiles,
        "background_tiles": n_background_tiles,
        "label_rows": n_label_rows,
    }


def main(config_path: Path) -> None:
    config = RunConfig.from_yaml(config_path)
    p = config.params
    rng = random.Random(config.seed)

    data_root = Path(p["data_root"])
    labels_root = Path(p["labels_root"])
    dataset_dir = Path(p["dataset_dir"])

    train_labels = load_labels_csv(labels_root / "train.csv")
    val_labels = load_labels_csv(labels_root / "validation.csv")

    train_stats = _build_split(
        split_name="train",
        scene_ids=p["train_scenes"],
        data_root=data_root / "train",
        labels=train_labels,
        dataset_dir=dataset_dir,
        tile_size=p["tile_size"],
        overlap=p["overlap"],
        background_tile_sample_rate=p["background_tile_sample_rate"],
        min_box_size_px=p["min_box_size_px"],
        rng=rng,
    )
    val_stats = _build_split(
        split_name="val",
        scene_ids=p["val_scenes"],
        data_root=data_root / "validation",
        labels=val_labels,
        dataset_dir=dataset_dir,
        tile_size=p["tile_size"],
        overlap=p["overlap"],
        background_tile_sample_rate=p["background_tile_sample_rate"],
        min_box_size_px=p["min_box_size_px"],
        rng=rng,
    )

    data_yaml = {
        "path": str(dataset_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: "vessel"},
    }
    with (dataset_dir / "data.yaml").open("w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    stats = {"train": train_stats, "val": val_stats}
    print(f"wrote dataset to {dataset_dir}")
    print(yaml.safe_dump(stats, sort_keys=False))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    main(path)
