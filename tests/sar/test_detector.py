from pathlib import Path

import rasterio

from marlin.data.scene import XView3Scene
from marlin.data.synthetic import generate_synthetic_scene
from marlin.data.tiling import TileSpec, generate_tile_grid
from marlin.sar.detector import detect_in_scene, detect_in_tile
from marlin.sar.schemas import CFARConfig, NMSConfig


def _make_scene(tmp_path: Path, scene_id: str, **kwargs):
    labels = generate_synthetic_scene(tmp_path, scene_id, **kwargs)
    scene = XView3Scene.open(tmp_path, scene_id)
    return scene, labels


def test_detect_in_tile_recovers_injected_vessels(tmp_path: Path):
    scene, labels = _make_scene(
        tmp_path, "scene_det", height=200, width=200, n_vessels=4, seed=0, vessel_signal_db=25.0
    )
    tile = TileSpec(row_off=0, col_off=0, height=200, width=200)

    detections = detect_in_tile(scene, tile)

    assert len(detections) > 0
    for d in detections:
        assert d.scene_id == "scene_det"
        assert -90 <= d.lat <= 90
        assert -180 <= d.lon <= 180

    # most injected labels should have a detection nearby
    hits = 0
    for _, label in labels.iterrows():
        if any(
            abs(d.detect_scene_row - label["detect_scene_row"]) <= 3
            and abs(d.detect_scene_column - label["detect_scene_column"]) <= 3
            for d in detections
        ):
            hits += 1
    assert hits >= len(labels) // 2  # a loose sanity bound on a heuristic baseline


def test_detect_in_tile_returns_nothing_without_injected_signal(tmp_path: Path):
    scene, _ = _make_scene(
        tmp_path,
        "scene_clutter",
        height=200,
        width=200,
        n_vessels=4,
        seed=0,
        inject_vessel_signal=False,
    )
    tile = TileSpec(row_off=0, col_off=0, height=200, width=200)

    detections = detect_in_tile(scene, tile, cfar_config=CFARConfig(threshold_factor=6.0))
    assert len(detections) == 0


def test_detect_in_scene_merges_overlap_duplicates(tmp_path: Path):
    scene, labels = _make_scene(
        tmp_path, "scene_overlap", height=300, width=300, n_vessels=5, seed=1, vessel_signal_db=25.0
    )
    tiles = generate_tile_grid(scene.height, scene.width, tile_size=200, overlap=0.5)
    assert len(tiles) > 1  # must actually produce overlap to be a meaningful test

    detections = detect_in_scene(scene, tiles, nms_config=NMSConfig(min_distance_px=5.0))

    # no two kept detections should be within the suppression radius of each other
    for i, a in enumerate(detections):
        for b in detections[i + 1 :]:
            dist_sq = (a.detect_scene_row - b.detect_scene_row) ** 2 + (
                a.detect_scene_column - b.detect_scene_column
            ) ** 2
            assert dist_sq >= 5.0**2


def test_detect_in_tile_excludes_land(tmp_path: Path):
    scene, labels = _make_scene(
        tmp_path, "scene_land", height=200, width=200, n_vessels=1, seed=2, vessel_signal_db=30.0
    )
    row, col = int(labels.iloc[0]["detect_scene_row"]), int(labels.iloc[0]["detect_scene_column"])

    # Mark the vessel's own pixel as land directly in the owi_mask file.
    mask_path = scene.channel_path("owi_mask")
    with rasterio.open(mask_path, "r+") as ds:
        data = ds.read(1)
        data[row, col] = 1
        ds.write(data, 1)

    tile = TileSpec(row_off=0, col_off=0, height=200, width=200)
    detections = detect_in_tile(scene, tile)

    assert all((d.detect_scene_row, d.detect_scene_column) != (row, col) for d in detections)
