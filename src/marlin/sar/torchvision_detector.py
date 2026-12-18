"""Stretch goal: a torchvision-based SAR detector (RetinaNet or Faster R-CNN).

Not implemented. Left as a clean extension point: it would subclass
`Detector` the same way `YoloDetector` does, loading a torchvision
detection model and applying the same VV/VH/ratio 3-channel adapter
(`marlin.data.channels.sar_to_three_channel_uint8`) used by the YOLO path, so
all detectors share identical preprocessing.
"""

from __future__ import annotations

from marlin.data.scene import XView3Scene
from marlin.data.tiling import TileSpec
from marlin.sar.detector_base import Detector
from marlin.sar.schemas import SARDetection


class TorchvisionDetector(Detector):
    """TODO (stretch goal): wrap `torchvision.models.detection.retinanet_*` or
    `fasterrcnn_*`, fine-tuned the same way as `YoloDetector`."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "TorchvisionDetector is a stretch goal, not yet implemented. "
            "Use YoloDetector for now."
        )

    def detect_in_tile(
        self, scene: XView3Scene, tile: TileSpec, channel: str = "VV"
    ) -> list[SARDetection]:
        raise NotImplementedError
