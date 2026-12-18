"""Abstract interface every SAR vessel detector implements, so
`scripts/detect_scene.py` and `marlin.fusion` can work with any of them
(`YoloDetector`, the stubbed `TorchvisionDetector`/`TransformerDetector`, or a
future addition) without caring which one produced the detections.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from marlin.data.scene import XView3Scene
from marlin.data.tiling import TileSpec
from marlin.sar.schemas import SARDetection


class Detector(ABC):
    """A SAR vessel detector that scores one tile at a time."""

    @abstractmethod
    def detect_in_tile(
        self, scene: XView3Scene, tile: TileSpec, channel: str = "VV"
    ) -> list[SARDetection]:
        """Runs detection on one tile, returning detections already converted
        to scene pixel coordinates and lon/lat (see e.g.
        `marlin.data.tiling.tile_to_scene_pixel`)."""
        raise NotImplementedError
