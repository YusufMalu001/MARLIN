"""Converts xView3 point labels to per-tile YOLO format.

xView3 labels are points, not boxes. We synthesize a small box around each
point — sized from `vessel_length_m` when available and configured, otherwise
a fixed fallback — because YOLO needs a box. The box size is therefore an
estimate, not a measured extent; `is_fishing` and `vessel_length_m` are kept as
side attributes in a parquet sidecar (not encodable in the YOLO line itself),
along with a `weight` the training loop can use to down-weight low-confidence
labels instead of training on them at full strength.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from marlin.data.channels import sar_to_three_channel_uint8
from marlin.data.schemas import YoloConversionConfig
from marlin.data.tiling import TileSpec, scene_to_tile_pixel

_CONFIDENCE_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def _confidence_rank(confidence: object) -> int | None:
    if confidence is None or (isinstance(confidence, float) and pd.isna(confidence)):
        return None
    return _CONFIDENCE_ORDER.get(str(confidence).upper())


def _box_size_px(
    vessel_length_m: float | None, pixel_size_m: float, config: YoloConversionConfig
) -> float:
    if config.use_vessel_length and vessel_length_m is not None and vessel_length_m > 0:
        return max(config.min_box_size_px, vessel_length_m / pixel_size_m)
    return max(config.min_box_size_px, config.fallback_box_size_px)


def labels_in_tile(labels: pd.DataFrame, tile: TileSpec) -> pd.DataFrame:
    """Labels (in scene pixel coordinates) whose point falls inside `tile`."""
    row = labels["detect_scene_row"]
    col = labels["detect_scene_column"]
    in_rows = (row >= tile.row_off) & (row < tile.row_off + tile.height)
    in_cols = (col >= tile.col_off) & (col < tile.col_off + tile.width)
    return labels.loc[in_rows & in_cols].reset_index(drop=True)


def convert_tile_labels(
    labels: pd.DataFrame,
    tile: TileSpec,
    pixel_size_m: float,
    config: YoloConversionConfig | None = None,
) -> tuple[list[str], pd.DataFrame]:
    """Converts labels already confined to `tile` (see `labels_in_tile`) into
    YOLO-format lines plus a sidecar DataFrame of side attributes, in the same
    row order as the YOLO lines.

    A label below `config.min_confidence` is dropped if `config.drop_low_confidence`
    is True, else kept with `weight = config.low_confidence_weight` in the sidecar.
    """
    config = config or YoloConversionConfig()
    min_rank = (
        _CONFIDENCE_ORDER.get(config.min_confidence.upper()) if config.min_confidence else None
    )

    yolo_lines: list[str] = []
    sidecar_rows: list[dict] = []

    for _, label in labels.iterrows():
        rank = _confidence_rank(label.get("confidence"))
        below_threshold = min_rank is not None and rank is not None and rank < min_rank
        if below_threshold and config.drop_low_confidence:
            continue
        weight = config.low_confidence_weight if below_threshold else 1.0

        tile_row, tile_col = scene_to_tile_pixel(
            tile, label["detect_scene_row"], label["detect_scene_column"]
        )
        box_px = _box_size_px(label.get("vessel_length_m"), pixel_size_m, config)

        x_center = tile_col / tile.width
        y_center = tile_row / tile.height
        box_w = min(1.0, box_px / tile.width)
        box_h = min(1.0, box_px / tile.height)

        yolo_lines.append(
            f"{config.class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
        )
        sidecar_rows.append(
            {
                "detect_id": label.get("detect_id"),
                "is_fishing": label.get("is_fishing"),
                "vessel_length_m": label.get("vessel_length_m"),
                "confidence": label.get("confidence"),
                "weight": weight,
            }
        )

    sidecar = pd.DataFrame.from_records(
        sidecar_rows,
        columns=["detect_id", "is_fishing", "vessel_length_m", "confidence", "weight"],
    )
    return yolo_lines, sidecar


def write_tile_yolo(
    yolo_lines: list[str], sidecar: pd.DataFrame, tile_stem: Path
) -> tuple[Path, Path]:
    """Writes `<tile_stem>.txt` (YOLO labels) and `<tile_stem>_sidecar.parquet`."""
    tile_stem = Path(tile_stem)
    tile_stem.parent.mkdir(parents=True, exist_ok=True)
    txt_path = tile_stem.with_suffix(".txt")
    parquet_path = tile_stem.with_name(tile_stem.name + "_sidecar.parquet")

    txt_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""))
    sidecar.to_parquet(parquet_path)
    return txt_path, parquet_path


def write_tile_image(vv_tile: np.ndarray, vh_tile: np.ndarray, tile_stem: Path) -> Path:
    """Writes `<tile_stem>.png`: the 3-channel (VV, VH, VV/VH-ratio-or-zero)
    uint8 adapter image ultralytics trains/infers on, built from the tile's raw
    VV/VH dB arrays via `sar_to_three_channel_uint8` (shared with
    `marlin.sar.yolo_detector` so inference preprocessing matches training)."""
    tile_stem = Path(tile_stem)
    tile_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = tile_stem.with_suffix(".png")

    image = sar_to_three_channel_uint8(vv_tile, vh_tile)
    Image.fromarray(image, mode="RGB").save(png_path)
    return png_path
