import importlib.util
import random
import sys
from pathlib import Path

from marlin.data.synthetic import generate_synthetic_scene

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "build_yolo_dataset.py"
_spec = importlib.util.spec_from_file_location("build_yolo_dataset", _SCRIPT_PATH)
build_yolo_dataset = importlib.util.module_from_spec(_spec)
sys.modules["build_yolo_dataset"] = build_yolo_dataset
_spec.loader.exec_module(build_yolo_dataset)


def test_build_split_writes_images_and_labels(tmp_path):
    scenes_root = tmp_path / "scenes"
    labels = generate_synthetic_scene(
        scenes_root, "scene_a", height=300, width=300, n_vessels=4, seed=1
    )

    dataset_dir = tmp_path / "dataset"
    stats = build_yolo_dataset._build_split(
        split_name="train",
        scene_ids=["scene_a"],
        data_root=scenes_root,
        labels=labels,
        dataset_dir=dataset_dir,
        tile_size=150,
        overlap=0.1,
        background_tile_sample_rate=1.0,
        min_box_size_px=6.0,
        rng=random.Random(0),
    )

    images = list((dataset_dir / "images" / "train").glob("*.png"))
    label_files = list((dataset_dir / "labels" / "train").glob("*.txt"))
    assert len(images) > 0
    assert len(label_files) == len(images)
    assert stats["labelled_tiles"] + stats["background_tiles"] == len(images)
    assert stats["label_rows"] > 0


def test_build_split_background_sample_rate_zero_skips_empty_tiles(tmp_path):
    scenes_root = tmp_path / "scenes"
    labels = generate_synthetic_scene(
        scenes_root, "scene_b", height=300, width=300, n_vessels=1, seed=2
    )

    dataset_dir = tmp_path / "dataset"
    stats = build_yolo_dataset._build_split(
        split_name="train",
        scene_ids=["scene_b"],
        data_root=scenes_root,
        labels=labels,
        dataset_dir=dataset_dir,
        tile_size=150,
        overlap=0.1,
        background_tile_sample_rate=0.0,
        min_box_size_px=6.0,
        rng=random.Random(0),
    )

    assert stats["background_tiles"] == 0
    images = list((dataset_dir / "images" / "train").glob("*.png"))
    assert len(images) == stats["labelled_tiles"]
