"""Synthetic xView3-style scene generator.

Writes a scene directory with the same channel-file layout and label-row schema
as a real xView3-SAR scene (see CHANNEL_FILES / LABEL_REQUIRED_COLUMNS in
schemas.py), so the rest of marlin.data can be built and tested without the real
(hundreds-of-GB) dataset. See scripts/download_xview3_subset.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import rasterio
from rasterio.transform import Affine, from_origin

from marlin.data.schemas import CHANNEL_FILES


def _inject_point_signal(
    array: np.ndarray, row: int, col: int, boost_db: float, radius: int
) -> None:
    """Adds a small, tapering brightness bump centered on (row, col), modeling a
    vessel's radar return against background clutter — without this, a
    synthetic scene's clutter is pure noise and no detector could ever find
    anything in it."""
    row_min, row_max = max(0, row - radius), min(array.shape[0], row + radius + 1)
    col_min, col_max = max(0, col - radius), min(array.shape[1], col + radius + 1)
    for rr in range(row_min, row_max):
        for cc in range(col_min, col_max):
            dist = ((rr - row) ** 2 + (cc - col) ** 2) ** 0.5
            attenuation = max(0.0, 1.0 - dist / (radius + 1))
            array[rr, cc] += boost_db * attenuation


def _write_geotiff(path: Path, array: np.ndarray, transform: Affine, crs: str) -> None:
    height, width = array.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=array.dtype,
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(array, 1)


def generate_synthetic_scene(
    out_dir: Path,
    scene_id: str,
    *,
    height: int = 256,
    width: int = 256,
    pixel_size_m: float = 10.0,
    n_vessels: int = 5,
    seed: int = 0,
    crs: str = "EPSG:32633",
    origin: tuple[float, float] = (500_000.0, 5_500_000.0),
    inject_vessel_signal: bool = True,
    vessel_signal_db: float = 15.0,
    vessel_signal_radius_px: int = 2,
) -> pd.DataFrame:
    """Writes a synthetic scene under `out_dir/scene_id/` and returns its labels.

    The returned DataFrame has the scene-local label columns (no `split` column —
    callers that need an official-split label table should assign one, as
    `marlin.data.splits.load_official_labels` does for real data).

    When `inject_vessel_signal` is True (the default), each generated label gets
    a small brightness bump in VV/VH at its pixel, modeling a vessel's radar
    return — this is what makes the scene detectable at all by a SAR detector
    (`marlin.sar`); without it, the backscatter channels are pure clutter.
    """
    rng = np.random.default_rng(seed)
    transform = from_origin(origin[0], origin[1], pixel_size_m, pixel_size_m)
    scene_dir = out_dir / scene_id
    scene_dir.mkdir(parents=True, exist_ok=True)

    channels = {
        "VV": rng.normal(loc=-20.0, scale=3.0, size=(height, width)).astype("float32"),
        "VH": rng.normal(loc=-25.0, scale=3.0, size=(height, width)).astype("float32"),
        "bathymetry": rng.normal(loc=-50.0, scale=10.0, size=(height, width)).astype("float32"),
        "wind_speed": rng.uniform(0.0, 15.0, size=(height, width)).astype("float32"),
        "wind_direction": rng.uniform(0.0, 360.0, size=(height, width)).astype("float32"),
        "owi_mask": np.zeros((height, width), dtype="uint8"),
    }

    rows = rng.integers(0, height, size=n_vessels)
    cols = rng.integers(0, width, size=n_vessels)

    if inject_vessel_signal:
        for i in range(n_vessels):
            r, c = int(rows[i]), int(cols[i])
            _inject_point_signal(channels["VV"], r, c, vessel_signal_db, vessel_signal_radius_px)
            _inject_point_signal(
                channels["VH"], r, c, vessel_signal_db * 0.7, vessel_signal_radius_px
            )

    for name, array in channels.items():
        _write_geotiff(scene_dir / CHANNEL_FILES[name], array, transform, crs)

    to_wgs84 = pyproj.Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    confidences = np.array(["HIGH", "MEDIUM", "LOW"])

    records = []
    for i in range(n_vessels):
        r, c = int(rows[i]), int(cols[i])
        x, y = transform @ (c + 0.5, r + 0.5)
        lon, lat = to_wgs84.transform(x, y)
        records.append(
            {
                "detect_id": f"{scene_id}_{i}",
                "scene_id": scene_id,
                "detect_scene_row": r,
                "detect_scene_column": c,
                "detect_lat": lat,
                "detect_lon": lon,
                "is_vessel": bool(rng.random() > 0.1),
                "is_fishing": bool(rng.random() > 0.5),
                "vessel_length_m": float(rng.uniform(5.0, 120.0)),
                "confidence": str(rng.choice(confidences)),
                "source": "synthetic",
            }
        )
    return pd.DataFrame.from_records(records)
