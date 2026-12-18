"""Shared schemas for module A (SAR vessel detection)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class CFARConfig(BaseModel):
    """Cell-averaging CFAR parameters.

    Background statistics are computed over a square ring: an outer window of
    half-size `background_radius`, minus an inner "guard" window of half-size
    `guard_radius` (excluded so the target's own energy doesn't pollute the
    background estimate it's compared against).
    """

    guard_radius: int = 2
    background_radius: int = 10
    # 3.0 (a common CFAR "k" in textbook examples) produces hundreds of false
    # alarms per scene at xView3 scale: a 600x600 tile has ~360k pixels, and
    # even a per-pixel false-alarm probability of ~0.1% adds up across all of
    # them. 5.0 was the smallest factor that gave 0 false positives against
    # the synthetic sanity scene in scripts/run_sar_baseline_sanity.py — see
    # PROGRESS.md for the actual sweep this was measured from.
    threshold_factor: float = 5.0
    min_background_pixels: int = 20


class NMSConfig(BaseModel):
    min_distance_px: float = 5.0


class YoloDetectorConfig(BaseModel):
    """Parameters for `marlin.sar.yolo_detector.YoloDetector`."""

    weights_path: str = "yolov8s.pt"
    confidence_threshold: float = 0.25
    nms_iou_threshold: float = 0.3
    imgsz: int = 832
    # pos_uncertainty_m = scene.pixel_size_m * this constant. An assumed
    # localization error in pixels, not a value measured against any ground
    # truth — document this honestly wherever pos_uncertainty_m is reported.
    assumed_localization_error_px: float = 2.0


class SARDetection(BaseModel):
    model_config = ConfigDict(frozen=True)

    det_id: str | None = None
    scene_id: str
    detect_scene_row: int
    detect_scene_column: int
    lon: float
    lat: float
    score: float
    detector: str = "cfar"
    channel: str = "VV"
    # Populated by bbox-producing detectors (e.g. YoloDetector); CFAR is a
    # point detector and leaves this None.
    bbox_px: tuple[float, float, float, float] | None = None
    acquisition_time: datetime | None = None
    est_length_m: float | None = None
    # Only set for detectors that compute it (e.g. YoloDetectorConfig's
    # pixel_size_m * assumed_localization_error_px); None for CFAR, which has
    # never had this estimated.
    pos_uncertainty_m: float | None = None
