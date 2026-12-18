"""End-to-end check: synthetic scenes -> official labels -> subset selection ->
tiling -> YOLO conversion -> scene density, all wired together as P1's data
layer is actually meant to be used."""

from pathlib import Path

import pandas as pd

from marlin.data.density import compute_scene_density, tag_density, write_scene_stats
from marlin.data.labels import assert_split_integrity, labels_for_scene
from marlin.data.scene import XView3Scene
from marlin.data.schemas import SubsetConfig
from marlin.data.splits import select_subset, write_subset_yaml
from marlin.data.synthetic import generate_synthetic_scene
from marlin.data.tiling import generate_tile_grid, read_tile
from marlin.data.yolo import convert_tile_labels, labels_in_tile, write_tile_yolo


def test_full_data_layer_pipeline(tmp_path: Path):
    scenes_root = tmp_path / "data" / "raw"
    all_labels = []
    scene_specs = [
        ("train_a", "train", 2),
        ("train_b", "train", 20),
        ("val_a", "validation", 5),
        ("test_a", "test", 8),
    ]
    for scene_id, split, n_vessels in scene_specs:
        labels = generate_synthetic_scene(
            scenes_root,
            scene_id,
            height=512,
            width=512,
            n_vessels=n_vessels,
            seed=hash(scene_id) % 1000,
        )
        labels["split"] = split
        all_labels.append(labels)

    all_labels_df = pd.concat(all_labels, ignore_index=True)
    assert_split_integrity(all_labels_df)  # no scene should land in two splits

    subset = select_subset(all_labels_df, SubsetConfig(seed=0, n_train=2, n_val=1, n_test=1))
    write_subset_yaml(subset, tmp_path / "configs" / "subset.yaml")
    assert set(subset["train"]) == {"train_a", "train_b"}

    densities = []
    for scene_id, split, _ in scene_specs:
        scene = XView3Scene.open(scenes_root, scene_id)
        scene_labels = labels_for_scene(all_labels_df, scene_id)

        tiles = generate_tile_grid(scene.height, scene.width, tile_size=256, overlap=0.25)
        assert len(tiles) > 0

        total_yolo_lines = 0
        for tile_idx, tile in enumerate(tiles):
            vv_tile = read_tile(scene, "VV", tile)
            assert vv_tile.shape == (tile.height, tile.width)

            tile_labels = labels_in_tile(scene_labels, tile)
            yolo_lines, sidecar = convert_tile_labels(tile_labels, tile, scene.pixel_size_m)
            write_tile_yolo(
                yolo_lines, sidecar, tmp_path / "outputs" / scene_id / f"tile_{tile_idx}"
            )
            total_yolo_lines += len(yolo_lines)

        # every label must land in at least one tile (tiles overlap, so a label
        # can appear more than once — it must never be lost entirely)
        assert total_yolo_lines >= len(scene_labels)

        densities.append(
            compute_scene_density(
                scene_id, split, scene_labels, scene.width, scene.height, scene.pixel_size_m
            )
        )

    tagged = tag_density(densities)
    assert {d.density_tag for d in tagged} <= {"sparse", "dense"}

    stats_path = tmp_path / "outputs" / "data" / "scene_stats.csv"
    write_scene_stats(tagged, stats_path)
    stats_df = pd.read_csv(stats_path)
    assert len(stats_df) == len(scene_specs)
    assert set(stats_df["scene_id"]) == {s[0] for s in scene_specs}
