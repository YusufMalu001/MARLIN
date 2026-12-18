"""Scene-level SAR vessel detection: tiles a scene, runs CFAR + NMS per tile,
maps detections back to scene pixel / lon-lat coordinates, and merges
duplicate detections that fall in the overlap between adjacent tiles.
"""

from __future__ import annotations

import numpy as np

from marlin.data.scene import XView3Scene
from marlin.data.tiling import TileSpec, read_tile, tile_to_scene_pixel, tile_valid_mask
from marlin.sar.cfar import detect_candidates
from marlin.sar.nms import non_max_suppression
from marlin.sar.schemas import CFARConfig, NMSConfig, SARDetection


def _tile_valid_mask(scene: XView3Scene, tile: TileSpec) -> np.ndarray:
    if "owi_mask" not in scene.available_channels:
        return np.ones((tile.height, tile.width), dtype=bool)
    owi_tile = read_tile(scene, "owi_mask", tile)
    return tile_valid_mask(owi_tile)


def detect_in_tile(
    scene: XView3Scene,
    tile: TileSpec,
    channel: str = "VV",
    cfar_config: CFARConfig | None = None,
    nms_config: NMSConfig | None = None,
) -> list[SARDetection]:
    """Runs CFAR + NMS on one tile, returning detections in scene coordinates."""
    cfar_config = cfar_config or CFARConfig()
    nms_config = nms_config or NMSConfig()

    array = read_tile(scene, channel, tile)
    valid_mask = _tile_valid_mask(scene, tile)

    candidates = detect_candidates(array, valid_mask, cfar_config)
    candidates = non_max_suppression(candidates, nms_config.min_distance_px)

    detections = []
    for tile_row, tile_col, score in candidates:
        scene_row, scene_col = tile_to_scene_pixel(tile, tile_row, tile_col)
        lon, lat = scene.pixel_to_lonlat(scene_row, scene_col)
        detections.append(
            SARDetection(
                scene_id=scene.scene_id,
                detect_scene_row=int(round(scene_row)),
                detect_scene_column=int(round(scene_col)),
                lon=lon,
                lat=lat,
                score=score,
                channel=channel,
            )
        )
    return detections


def _merge_across_tiles(
    detections: list[SARDetection], min_distance_px: float
) -> list[SARDetection]:
    """Tile overlap can produce near-duplicate detections of the same vessel
    from adjacent tiles; this runs NMS again in scene coordinates to merge
    them, keeping the highest-scoring copy."""
    if not detections:
        return []
    tuples = [(d.detect_scene_row, d.detect_scene_column, d.score) for d in detections]
    kept_tuples = non_max_suppression(tuples, min_distance_px)

    kept = []
    remaining = list(zip(detections, tuples, strict=True))
    for target in kept_tuples:
        for i, (detection, t) in enumerate(remaining):
            if t == target:
                kept.append(detection)
                del remaining[i]
                break
    return kept


def detect_in_scene(
    scene: XView3Scene,
    tiles: list[TileSpec],
    channel: str = "VV",
    cfar_config: CFARConfig | None = None,
    nms_config: NMSConfig | None = None,
) -> list[SARDetection]:
    """Detects vessels across every tile, then merges duplicates created by
    tile overlap. See `marlin.data.tiling.generate_tile_grid` for `tiles`."""
    nms_config = nms_config or NMSConfig()

    all_detections: list[SARDetection] = []
    for tile in tiles:
        all_detections.extend(detect_in_tile(scene, tile, channel, cfar_config, nms_config))

    return _merge_across_tiles(all_detections, nms_config.min_distance_px)
