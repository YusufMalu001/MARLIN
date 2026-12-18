from pathlib import Path

import numpy as np
import pytest

from marlin.data.scene import XView3Scene
from marlin.data.synthetic import generate_synthetic_scene
from marlin.data.tiling import (
    generate_tile_grid,
    lonlat_to_tile_pixel,
    normalize_db,
    read_tile,
    scene_to_tile_pixel,
    tile_to_lonlat,
    tile_to_scene_pixel,
    tile_valid_mask,
)


def test_generate_tile_grid_covers_whole_scene_uniformly():
    tiles = generate_tile_grid(scene_height=1000, scene_width=900, tile_size=400, overlap=0.25)

    assert all(t.height == 400 and t.width == 400 for t in tiles)
    # every tile must stay in-bounds
    assert all(t.row_off + t.height <= 1000 for t in tiles)
    assert all(t.col_off + t.width <= 900 for t in tiles)
    # the scene's far edge must be covered by some tile
    assert any(t.row_off + t.height == 1000 for t in tiles)
    assert any(t.col_off + t.width == 900 for t in tiles)


def test_generate_tile_grid_scene_smaller_than_tile():
    tiles = generate_tile_grid(scene_height=100, scene_width=50, tile_size=800, overlap=0.25)
    assert len(tiles) == 1
    assert tiles[0].height == 100
    assert tiles[0].width == 50


def test_generate_tile_grid_rejects_bad_overlap():
    with pytest.raises(ValueError):
        generate_tile_grid(100, 100, tile_size=10, overlap=1.0)


def test_tile_scene_pixel_round_trip():
    tiles = generate_tile_grid(1000, 1000, tile_size=400, overlap=0.25)
    tile = tiles[-1]

    scene_row, scene_col = tile_to_scene_pixel(tile, 12.5, 7.0)
    back_row, back_col = scene_to_tile_pixel(tile, scene_row, scene_col)

    assert back_row == pytest.approx(12.5)
    assert back_col == pytest.approx(7.0)


def test_tile_lonlat_round_trip(tmp_path: Path):
    generate_synthetic_scene(tmp_path, "scene_tile", height=500, width=500, n_vessels=1, seed=0)
    scene = XView3Scene.open(tmp_path, "scene_tile")
    tiles = generate_tile_grid(scene.height, scene.width, tile_size=300, overlap=0.25)
    tile = tiles[1]

    lon, lat = tile_to_lonlat(scene, tile, 10.0, 20.0)
    row, col = lonlat_to_tile_pixel(scene, tile, lon, lat)

    assert row == pytest.approx(10.0, abs=1e-6)
    assert col == pytest.approx(20.0, abs=1e-6)


def test_read_tile_matches_requested_shape(tmp_path: Path):
    generate_synthetic_scene(tmp_path, "scene_read", height=200, width=200, n_vessels=1, seed=0)
    scene = XView3Scene.open(tmp_path, "scene_read")
    tiles = generate_tile_grid(scene.height, scene.width, tile_size=128, overlap=0.0)

    for tile in tiles:
        array = read_tile(scene, "VV", tile)
        assert array.shape == (tile.height, tile.width)


def test_normalize_db_clips_and_rescales():
    array = np.array([-50.0, -35.0, -15.0, 5.0, 20.0])
    normalized = normalize_db(array, clip_min=-35.0, clip_max=5.0)

    assert normalized[0] == 0.0  # clipped below range
    assert normalized[1] == 0.0
    assert normalized[-1] == 1.0  # clipped above range
    assert 0.0 <= normalized[2] <= 1.0


def test_normalize_db_rejects_bad_range():
    with pytest.raises(ValueError):
        normalize_db(np.array([0.0]), clip_min=5.0, clip_max=5.0)


def test_tile_valid_mask_flags_nonzero_as_invalid():
    owi_tile = np.array([[0, 0, 1], [0, 2, 0]])
    mask = tile_valid_mask(owi_tile)

    assert mask.tolist() == [[True, True, False], [True, False, True]]
