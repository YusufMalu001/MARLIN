"""Sliding-window tiling over a scene: tile grid, nodata/land handling, dB
normalization, and tile-pixel <-> scene-pixel <-> lon/lat coordinate mapping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from marlin.data.scene import XView3Scene

DEFAULT_TILE_SIZE = 800
DEFAULT_OVERLAP = 0.25

# owiMask convention assumed here: 0 == valid ocean; any non-zero value marks
# land / ice / no-data, per the xView3 data card. Re-check against real data —
# this is the one part of the pipeline most likely to need adjustment once
# real scenes are available (see scripts/download_xview3_subset.md).
OWI_MASK_VALID_VALUE = 0

DEFAULT_DB_CLIP_MIN = -35.0
DEFAULT_DB_CLIP_MAX = 5.0


@dataclass(frozen=True)
class TileSpec:
    """A tile's placement within its parent scene, in scene pixel coordinates."""

    row_off: int
    col_off: int
    height: int
    width: int

    @property
    def tile_id(self) -> str:
        return f"r{self.row_off}_c{self.col_off}_{self.height}x{self.width}"


def _axis_offsets(scene_len: int, tile_len: int, stride: int) -> list[int]:
    if scene_len <= tile_len:
        return [0]
    offsets = list(range(0, scene_len - tile_len + 1, stride))
    last = scene_len - tile_len
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


def generate_tile_grid(
    scene_height: int,
    scene_width: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: float = DEFAULT_OVERLAP,
) -> list[TileSpec]:
    """Lays out sliding-window tiles covering the whole scene. Where the scene
    is at least as large as `tile_size`, every tile is exactly `tile_size`
    square (the last row/column of tiles is pulled back to stay in-bounds
    rather than shrunk, so tile size is uniform for model input). Where the
    scene is smaller than `tile_size`, a single tile covering the whole scene
    is returned."""
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    stride = max(1, round(tile_size * (1 - overlap)))

    row_offsets = _axis_offsets(scene_height, tile_size, stride)
    col_offsets = _axis_offsets(scene_width, tile_size, stride)

    tiles = []
    for row_off in row_offsets:
        for col_off in col_offsets:
            height = min(tile_size, scene_height - row_off)
            width = min(tile_size, scene_width - col_off)
            tiles.append(TileSpec(row_off, col_off, height, width))
    return tiles


def tile_to_scene_pixel(tile: TileSpec, tile_row: float, tile_col: float) -> tuple[float, float]:
    return tile.row_off + tile_row, tile.col_off + tile_col


def scene_to_tile_pixel(tile: TileSpec, scene_row: float, scene_col: float) -> tuple[float, float]:
    return scene_row - tile.row_off, scene_col - tile.col_off


def tile_to_lonlat(
    scene: XView3Scene, tile: TileSpec, tile_row: float, tile_col: float
) -> tuple[float, float]:
    scene_row, scene_col = tile_to_scene_pixel(tile, tile_row, tile_col)
    return scene.pixel_to_lonlat(scene_row, scene_col)


def lonlat_to_tile_pixel(
    scene: XView3Scene, tile: TileSpec, lon: float, lat: float
) -> tuple[float, float]:
    scene_row, scene_col = scene.lonlat_to_pixel(lon, lat)
    return scene_to_tile_pixel(tile, scene_row, scene_col)


def read_tile(scene: XView3Scene, channel: str, tile: TileSpec) -> np.ndarray:
    return scene.read_window(channel, tile.row_off, tile.col_off, tile.height, tile.width)


def normalize_db(
    array: np.ndarray,
    clip_min: float = DEFAULT_DB_CLIP_MIN,
    clip_max: float = DEFAULT_DB_CLIP_MAX,
) -> np.ndarray:
    """Clips a dB-valued array to [clip_min, clip_max] and rescales to [0, 1]."""
    if clip_max <= clip_min:
        raise ValueError(f"clip_max ({clip_max}) must be > clip_min ({clip_min})")
    clipped = np.clip(array, clip_min, clip_max)
    return (clipped - clip_min) / (clip_max - clip_min)


def tile_valid_mask(owi_mask_tile: np.ndarray) -> np.ndarray:
    """True where the pixel is valid ocean (not land/ice/no-data), per the
    OWI_MASK_VALID_VALUE convention documented above this module."""
    return owi_mask_tile == OWI_MASK_VALID_VALUE
