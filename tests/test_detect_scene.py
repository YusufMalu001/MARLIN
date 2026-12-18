import importlib.util
import sys
from pathlib import Path

import geopandas as gpd

from marlin.pipeline.config import RunConfig
from marlin.sar.schemas import SARDetection

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "detect_scene.py"
_spec = importlib.util.spec_from_file_location("detect_scene", _SCRIPT_PATH)
detect_scene_module = importlib.util.module_from_spec(_spec)
sys.modules["detect_scene"] = detect_scene_module
_spec.loader.exec_module(detect_scene_module)


def _detection(**overrides) -> SARDetection:
    fields = {
        "scene_id": "scene_a",
        "detect_scene_row": 10,
        "detect_scene_column": 20,
        "lon": 1.0,
        "lat": 2.0,
        "score": 0.9,
        "detector": "yolo",
        "channel": "VV+VH",
        "bbox_px": (0.0, 0.0, 10.0, 10.0),
        "pos_uncertainty_m": 20.0,
    }
    fields.update(overrides)
    return SARDetection(**fields)


def test_merge_tile_detections_drops_overlapping_duplicate():
    same_vessel_tile_a = _detection(score=0.95, bbox_px=(500.0, 500.0, 520.0, 520.0))
    same_vessel_tile_b = _detection(score=0.80, bbox_px=(503.0, 502.0, 523.0, 522.0))
    distinct_vessel = _detection(score=0.70, bbox_px=(2000.0, 2000.0, 2020.0, 2020.0))

    merged = detect_scene_module.merge_tile_detections(
        [same_vessel_tile_a, same_vessel_tile_b, distinct_vessel], iou_threshold=0.3
    )

    assert len(merged) == 2
    scores = {d.score for d in merged}
    assert scores == {0.95, 0.70}


def test_merge_tile_detections_keeps_point_detections_without_bbox():
    point_detection = _detection(bbox_px=None, detector="cfar", score=0.5)
    merged = detect_scene_module.merge_tile_detections([point_detection], iou_threshold=0.3)
    assert merged == [point_detection]


def test_write_detections_round_trips_required_schema(tmp_path):
    detections = [
        _detection(det_id="scene_a_0"),
        _detection(det_id="scene_a_1", score=0.6, bbox_px=None, est_length_m=55.0),
    ]
    parquet_path, geojson_path = detect_scene_module.write_detections(detections, tmp_path)

    assert parquet_path.exists()
    assert geojson_path.exists()

    gdf = gpd.read_parquet(parquet_path)
    for column in detect_scene_module.REQUIRED_COLUMNS:
        assert column in gdf.columns
    assert len(gdf) == 2
    assert gdf.loc[gdf["det_id"] == "scene_a_0", "bbox_px"].iloc[0] is not None


def test_resolve_weights_path_falls_back_to_base_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = RunConfig(run_id="run_a", seed=0, params={"base_weights": "yolov8s.pt"})
    assert detect_scene_module.resolve_weights_path(config) == "yolov8s.pt"


def test_resolve_weights_path_prefers_trained_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = RunConfig(run_id="run_b", seed=0, params={"base_weights": "yolov8s.pt"})
    trained = config.output_dir() / "train" / "weights" / "best.pt"
    trained.parent.mkdir(parents=True)
    trained.write_bytes(b"fake-weights")

    assert detect_scene_module.resolve_weights_path(config) == str(trained)


def test_write_detections_empty_list(tmp_path):
    parquet_path, geojson_path = detect_scene_module.write_detections([], tmp_path)
    gdf = gpd.read_parquet(parquet_path)
    assert len(gdf) == 0
    for column in detect_scene_module.REQUIRED_COLUMNS:
        assert column in gdf.columns
