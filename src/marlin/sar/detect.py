"""Runs the YOLO detector over one whole scene: tiled inference -> IoU-based
NMS merge across tile overlaps -> scene-level detections.

Shared by `scripts/detect_scene.py` (standalone CLI) and
`marlin.pipeline.orchestrator` (end-to-end pipeline), so there is one
implementation of real-scene detection, not two.
"""

from __future__ import annotations

from pathlib import Path

from marlin.data.scene import XView3Scene
from marlin.data.tiling import generate_tile_grid
from marlin.pipeline.config import RunConfig
from marlin.sar.nms import non_max_suppression_bbox
from marlin.sar.schemas import SARDetection, YoloDetectorConfig
from marlin.sar.yolo_detector import YoloDetector


def resolve_weights_path(config: RunConfig) -> str:
    trained = config.output_dir() / "train" / "weights" / "best.pt"
    if trained.exists():
        return str(trained)
    return config.params["base_weights"]


def merge_tile_detections(
    detections: list[SARDetection], iou_threshold: float
) -> list[SARDetection]:
    """Merges near-duplicate detections of the same vessel produced by
    adjacent, overlapping tiles, keeping the highest-scoring copy of each."""
    without_bbox = [d for d in detections if d.bbox_px is None]
    with_bbox = [d for d in detections if d.bbox_px is not None]

    candidates = [(d.bbox_px, d.score) for d in with_bbox]
    kept_pairs = non_max_suppression_bbox(candidates, iou_threshold)

    kept: list[SARDetection] = []
    remaining = list(zip(with_bbox, candidates, strict=True))
    for target in kept_pairs:
        for i, (detection, pair) in enumerate(remaining):
            if pair == target:
                kept.append(detection)
                del remaining[i]
                break
    return kept + without_bbox


def detect_scene(
    scene_id: str,
    split: str,
    config: RunConfig,
    weights_path: str | None = None,
) -> list[SARDetection]:
    p = config.params
    data_root = Path(p["data_root"]) / split
    mapping_csv = (
        Path(p["labels_root"]) / "ESA_xView3_sceneName_mapping.csv"
        if "labels_root" in p
        else None
    )
    scene = XView3Scene.open(data_root, scene_id, mapping_csv=mapping_csv)
    tiles = generate_tile_grid(
        scene.height, scene.width, tile_size=p["tile_size"], overlap=p["overlap"]
    )

    detector_config = YoloDetectorConfig(
        weights_path=weights_path or resolve_weights_path(config),
        imgsz=p["imgsz"],
        assumed_localization_error_px=p["assumed_localization_error_px"],
        nms_iou_threshold=p["nms_iou_threshold"],
    )
    detector = YoloDetector(detector_config)

    all_detections: list[SARDetection] = []
    for tile in tiles:
        all_detections.extend(detector.detect_in_tile(scene, tile))

    merged = merge_tile_detections(all_detections, p["nms_iou_threshold"])
    with_ids = [
        d.model_copy(update={"det_id": f"{scene_id}_{i}"}) for i, d in enumerate(merged)
    ]
    return with_ids
