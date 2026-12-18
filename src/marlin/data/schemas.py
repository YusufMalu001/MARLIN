"""Shared typed schemas for the xView3-SAR data layer."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

Split = Literal["train", "validation", "test"]
DensityTag = Literal["sparse", "dense"]

# xView3 channel name -> on-disk GeoTIFF filename, per the xView3 data card.
# Verified 2026-12-18 against the real official "tiny set" download (see
# PROGRESS.md) — the wind channels use an "owi" prefix on disk, not the bare
# names this dict originally assumed before any real scene was available.
CHANNEL_FILES: dict[str, str] = {
    "VV": "VV_dB.tif",
    "VH": "VH_dB.tif",
    "bathymetry": "bathymetry.tif",
    "wind_speed": "owiWindSpeed.tif",
    "wind_direction": "owiWindDirection.tif",
    "wind_quality": "owiWindQuality.tif",
    "owi_mask": "owiMask.tif",
}

# The VV channel is required; it anchors the scene's geo-referencing. Everything
# else is "when available" per the task spec.
PRIMARY_CHANNEL = "VV"

LABEL_REQUIRED_COLUMNS = (
    "scene_id",
    "detect_scene_row",
    "detect_scene_column",
    "detect_lat",
    "detect_lon",
)


class SubsetConfig(BaseModel):
    """Config for `marlin.data.splits.select_subset`."""

    seed: int = 0
    n_train: int = 8
    n_val: int = 3
    n_test: int = 3
    # Target fraction of each split's picks that come from "sparse" scenes
    # (below-median vessel count), the rest from "dense" scenes.
    sparse_fraction: float = 0.5


class YoloConversionConfig(BaseModel):
    """Config for `marlin.data.yolo.convert_tile_labels`."""

    class_id: int = 0
    # Fallback half-extent (px) used as the box size when vessel_length_m is
    # unavailable or use_vessel_length is False.
    fallback_box_size_px: float = 10.0
    use_vessel_length: bool = True
    min_box_size_px: float = 6.0
    # Confidence levels below this are dropped entirely when drop_low_confidence
    # is True; otherwise they're kept but down-weighted in the sidecar.
    min_confidence: str | None = None
    drop_low_confidence: bool = False
    low_confidence_weight: float = 0.5


class SceneDensity(BaseModel):
    model_config = ConfigDict(frozen=True)

    scene_id: str
    split: Split
    n_vessels: int
    area_km2: float
    vessels_per_1000_km2: float
    density_tag: DensityTag | None = None
