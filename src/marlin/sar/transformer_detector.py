"""Stretch goal: a transformer-based SAR detector (e.g. RT-DETR).

Not implemented. Left as a clean extension point: ultralytics itself ships
RT-DETR, so this could become a thin variant of `YoloDetector` (same adapter,
different model class) rather than a wholly separate implementation — worth
revisiting once `YoloDetector` has a real trained baseline to compare against.
"""

from __future__ import annotations

from marlin.data.scene import XView3Scene
from marlin.data.tiling import TileSpec
from marlin.sar.detector_base import Detector
from marlin.sar.schemas import SARDetection


class TransformerDetector(Detector):
    """TODO (stretch goal): wrap an RT-DETR (or similar) model, fine-tuned the
    same way as `YoloDetector`."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "TransformerDetector is a stretch goal, not yet implemented. "
            "Use YoloDetector for now."
        )

    def detect_in_tile(
        self, scene: XView3Scene, tile: TileSpec, channel: str = "VV"
    ) -> list[SARDetection]:
        raise NotImplementedError
