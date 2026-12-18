"""YOLO-based SAR vessel detector (module A's deep-learning detector).

Uses the exact same VV/VH/ratio 3-channel adapter as the training dataset
builder (`marlin.data.yolo.write_tile_image`, both call
`marlin.data.channels.sar_to_three_channel_uint8`) so inference preprocessing
never drifts from what the model was trained on.
"""

from __future__ import annotations

import contextlib

import numpy as np

from marlin.data.channels import sar_to_three_channel_uint8
from marlin.data.scene import XView3Scene
from marlin.data.tiling import TileSpec, read_tile, tile_to_scene_pixel
from marlin.sar.detector_base import Detector
from marlin.sar.schemas import SARDetection, YoloDetectorConfig


class YoloDetector(Detector):
    def __init__(self, config: YoloDetectorConfig | None = None):
        self.config = config or YoloDetectorConfig()
        self._model = None  # loaded lazily so importing this module never requires torch to run

    def _load_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.config.weights_path)
        return self._model

    def detect_in_tile(
        self, scene: XView3Scene, tile: TileSpec, channel: str = "VV"
    ) -> list[SARDetection]:
        del channel  # YoloDetector always needs both VV and VH; a single channel isn't enough
        vv = read_tile(scene, "VV", tile).astype(np.float32)
        vh = read_tile(scene, "VH", tile).astype(np.float32)
        image = sar_to_three_channel_uint8(vv, vh)

        model = self._load_model()
        results = model.predict(
            image,
            imgsz=self.config.imgsz,
            conf=self.config.confidence_threshold,
            iou=self.config.nms_iou_threshold,
            verbose=False,
        )

        pixel_size_m = None
        with contextlib.suppress(ValueError):
            pixel_size_m = scene.pixel_size_m
        pos_uncertainty_m = (
            pixel_size_m * self.config.assumed_localization_error_px
            if pixel_size_m is not None
            else None
        )

        detections: list[SARDetection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for xyxy, score in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True
            ):
                x0, y0, x1, y1 = xyxy
                box_w_px, box_h_px = x1 - x0, y1 - y0

                # Convert both corners (not just the center) to scene-pixel
                # coordinates, so bbox_px is directly comparable - and
                # IoU-mergeable via non_max_suppression_bbox - across boxes
                # that came from different, differently-offset tiles.
                scene_row0, scene_col0 = tile_to_scene_pixel(tile, y0, x0)
                scene_row1, scene_col1 = tile_to_scene_pixel(tile, y1, x1)
                scene_row = (scene_row0 + scene_row1) / 2
                scene_col = (scene_col0 + scene_col1) / 2
                lon, lat = scene.pixel_to_lonlat(scene_row, scene_col)

                est_length_m = (
                    max(box_w_px, box_h_px) * pixel_size_m if pixel_size_m is not None else None
                )

                detections.append(
                    SARDetection(
                        scene_id=scene.scene_id,
                        detect_scene_row=int(round(scene_row)),
                        detect_scene_column=int(round(scene_col)),
                        lon=lon,
                        lat=lat,
                        score=float(score),
                        detector="yolo",
                        channel="VV+VH",
                        bbox_px=(
                            float(scene_col0),
                            float(scene_row0),
                            float(scene_col1),
                            float(scene_row1),
                        ),
                        acquisition_time=scene.acquisition_dt,
                        est_length_m=est_length_m,
                        pos_uncertainty_m=pos_uncertainty_m,
                    )
                )
        return detections
