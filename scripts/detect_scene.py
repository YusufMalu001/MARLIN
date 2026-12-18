"""Runs the YOLO detector over one whole scene: tiled inference -> IoU-based
NMS merge across tile overlaps -> scene-level detections -> geographic
coordinates -> GeoParquet + GeoJSON.

Usage:
    python scripts/detect_scene.py <scene_id> <split> [config_path] [weights_path]

    <split> is "train" or "validation" (matches data/raw/<split>/<scene_id>).
    [weights_path] defaults to the trained weights from
    outputs/detector/<run_id>/train/weights/best.pt if present, else falls
    back to the pretrained base weights (untrained on vessels - only useful
    for exercising the pipeline, not a claim of real detection quality).

Verify:
    python scripts/detect_scene.py 590dd08f71056cacv validation
    python -c "import geopandas as gpd; print(gpd.read_parquet(
        'outputs/detector_yolo_v1/detections/590dd08f71056cacv/detections.parquet'))"
"""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from marlin.data.scene import XView3Scene  # noqa: E402
from marlin.data.tiling import generate_tile_grid  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402
from marlin.sar.nms import non_max_suppression_bbox  # noqa: E402
from marlin.sar.schemas import SARDetection, YoloDetectorConfig  # noqa: E402
from marlin.sar.yolo_detector import YoloDetector  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/detector_yolo.yaml")

REQUIRED_COLUMNS = (
    "det_id",
    "scene_id",
    "lon",
    "lat",
    "score",
    "bbox_px",
    "acquisition_time",
    "est_length_m",
    "pos_uncertainty_m",
)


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
    scene = XView3Scene.open(data_root, scene_id)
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


def write_detections(detections: list[SARDetection], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [d.model_dump() for d in detections]
    df = pd.DataFrame.from_records(rows, columns=list(REQUIRED_COLUMNS))
    # bbox_px/acquisition_time aren't directly parquet/geojson-friendly as
    # pydantic tuples/datetimes in every backend - stringify bbox_px, leave
    # acquisition_time as-is (pandas handles datetime64 natively).
    df["bbox_px"] = df["bbox_px"].apply(lambda b: list(b) if b is not None else None)

    geometry = [Point(row["lon"], row["lat"]) for row in rows]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

    parquet_path = out_dir / "detections.parquet"
    geojson_path = out_dir / "detections.geojson"
    gdf.to_parquet(parquet_path)
    gdf.to_file(geojson_path, driver="GeoJSON")
    return parquet_path, geojson_path


def main(scene_id: str, split: str, config_path: Path, weights_path: str | None) -> None:
    config = RunConfig.from_yaml(config_path)
    detections = detect_scene(scene_id, split, config, weights_path)

    out_dir = config.output_dir() / "detections" / scene_id
    parquet_path, geojson_path = write_detections(detections, out_dir)

    print(f"{len(detections)} detections for scene {scene_id}")
    print(f"wrote {parquet_path}")
    print(f"wrote {geojson_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    scene_id_arg = sys.argv[1]
    split_arg = sys.argv[2]
    config_path_arg = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_CONFIG_PATH
    weights_path_arg = sys.argv[4] if len(sys.argv) > 4 else None
    main(scene_id_arg, split_arg, config_path_arg, weights_path_arg)
