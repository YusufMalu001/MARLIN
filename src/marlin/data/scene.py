"""XView3Scene: lazy, windowed access to one xView3-SAR scene on disk."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pyproj
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.windows import Window

from marlin.data.scene_mapping import load_scene_acquisition_times
from marlin.data.schemas import CHANNEL_FILES, PRIMARY_CHANNEL

# xView3 scene IDs commonly embed an 8-digit acquisition date (YYYYMMDD), e.g.
# "RS2_20190926_...". This is best-effort metadata, not load-bearing: if a
# scene_id doesn't match, acquisition_dt is simply None.
_DATE_IN_SCENE_ID = re.compile(r"(19|20)\d{6}")


def _parse_acquisition_dt(scene_id: str) -> datetime | None:
    match = _DATE_IN_SCENE_ID.search(scene_id)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(0), "%Y%m%d")
    except ValueError:
        return None


@dataclass(frozen=True)
class XView3Scene:
    """A single xView3-SAR scene. Pixel data is read lazily, per window."""

    scene_id: str
    root: Path
    acquisition_dt: datetime | None
    crs: CRS
    transform: Affine
    width: int
    height: int
    available_channels: tuple[str, ...]

    @classmethod
    def open(
        cls, scenes_root: Path, scene_id: str, mapping_csv: Path | None = None
    ) -> XView3Scene:
        scene_dir = Path(scenes_root) / scene_id
        primary_path = scene_dir / CHANNEL_FILES[PRIMARY_CHANNEL]
        if not primary_path.exists():
            raise FileNotFoundError(
                f"primary channel '{PRIMARY_CHANNEL}' missing for scene '{scene_id}': "
                f"expected {primary_path}"
            )
        with rasterio.open(primary_path) as ds:
            crs, transform = ds.crs, ds.transform
            width, height = ds.width, ds.height

        available = tuple(
            name for name, filename in CHANNEL_FILES.items() if (scene_dir / filename).exists()
        )
        acquisition_dt = _parse_acquisition_dt(scene_id)
        if mapping_csv is not None and Path(mapping_csv).exists():
            real_times = load_scene_acquisition_times(Path(mapping_csv))
            acquisition_dt = real_times.get(scene_id, acquisition_dt)
        return cls(
            scene_id=scene_id,
            root=scene_dir,
            acquisition_dt=acquisition_dt,
            crs=crs,
            transform=transform,
            width=width,
            height=height,
            available_channels=available,
        )

    def channel_path(self, channel: str) -> Path:
        if channel not in self.available_channels:
            raise KeyError(
                f"channel '{channel}' not available for scene '{self.scene_id}' "
                f"(available: {self.available_channels})"
            )
        return self.root / CHANNEL_FILES[channel]

    def read_window(
        self, channel: str, row_off: int, col_off: int, height: int, width: int
    ) -> np.ndarray:
        """Reads a single window of one channel without loading the full scene."""
        path = self.channel_path(channel)
        window = Window(col_off, row_off, width, height)
        with rasterio.open(path) as ds:
            return ds.read(1, window=window)

    def pixel_to_lonlat(self, row: float, col: float) -> tuple[float, float]:
        """Scene pixel (row, col) -> (lon, lat) in WGS84, via this scene's CRS."""
        x, y = self.transform @ (col, row)
        transformer = pyproj.Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(x, y)
        return lon, lat

    def lonlat_to_pixel(self, lon: float, lat: float) -> tuple[float, float]:
        """(lon, lat) in WGS84 -> scene pixel (row, col), via this scene's CRS."""
        transformer = pyproj.Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)
        x, y = transformer.transform(lon, lat)
        col, row = ~self.transform @ (x, y)
        return row, col

    @property
    def pixel_size_m(self) -> float:
        """Ground sample distance in metres, assuming square pixels and a
        projected (metric) CRS. Raises if the CRS is geographic (degrees)."""
        if self.crs.is_geographic:
            raise ValueError(
                f"scene '{self.scene_id}' has a geographic CRS ({self.crs}); "
                "pixel_size_m requires a projected CRS"
            )
        return abs(self.transform.a)
