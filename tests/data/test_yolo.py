from pathlib import Path

import pandas as pd
import pytest

from marlin.data.schemas import YoloConversionConfig
from marlin.data.tiling import TileSpec
from marlin.data.yolo import convert_tile_labels, labels_in_tile, write_tile_yolo

TILE = TileSpec(row_off=100, col_off=200, height=400, width=400)


def _label_row(**overrides) -> dict:
    row = {
        "detect_id": "d1",
        "detect_scene_row": 300,
        "detect_scene_column": 400,
        "vessel_length_m": 50.0,
        "is_fishing": True,
        "confidence": "HIGH",
    }
    row.update(overrides)
    return row


def test_labels_in_tile_filters_by_bounds():
    labels = pd.DataFrame(
        [
            _label_row(detect_id="inside", detect_scene_row=300, detect_scene_column=400),
            _label_row(detect_id="outside", detect_scene_row=50, detect_scene_column=50),
        ]
    )
    result = labels_in_tile(labels, TILE)
    assert list(result["detect_id"]) == ["inside"]


def test_convert_tile_labels_normalized_coords_in_range():
    labels = pd.DataFrame([_label_row()])
    yolo_lines, sidecar = convert_tile_labels(labels, TILE, pixel_size_m=10.0)

    assert len(yolo_lines) == 1
    class_id, x, y, w, h = yolo_lines[0].split()
    assert class_id == "0"
    for value in (float(x), float(y), float(w), float(h)):
        assert 0.0 <= value <= 1.0

    # (300, 400) in scene coords -> tile-local (200, 200) -> center of a 400x400 tile
    assert float(x) == pytest.approx(0.5)
    assert float(y) == pytest.approx(0.5)
    assert len(sidecar) == 1
    assert sidecar.iloc[0]["weight"] == 1.0


def test_convert_tile_labels_uses_vessel_length_for_box_size():
    labels = pd.DataFrame([_label_row(vessel_length_m=100.0)])
    config = YoloConversionConfig(use_vessel_length=True)
    yolo_lines, _ = convert_tile_labels(labels, TILE, pixel_size_m=10.0, config=config)

    _, _, _, w, _ = yolo_lines[0].split()
    # 100m / 10m/px = 10px box, over a 400px tile
    assert float(w) == pytest.approx(10.0 / 400.0)


def test_convert_tile_labels_falls_back_without_vessel_length():
    labels = pd.DataFrame([_label_row(vessel_length_m=None)])
    config = YoloConversionConfig(fallback_box_size_px=20.0)
    yolo_lines, _ = convert_tile_labels(labels, TILE, pixel_size_m=10.0, config=config)

    _, _, _, w, _ = yolo_lines[0].split()
    assert float(w) == pytest.approx(20.0 / 400.0)


def test_convert_tile_labels_drops_low_confidence_when_configured():
    labels = pd.DataFrame([_label_row(confidence="LOW")])
    config = YoloConversionConfig(min_confidence="MEDIUM", drop_low_confidence=True)
    yolo_lines, sidecar = convert_tile_labels(labels, TILE, pixel_size_m=10.0, config=config)

    assert yolo_lines == []
    assert len(sidecar) == 0


def test_convert_tile_labels_downweights_low_confidence_when_kept():
    labels = pd.DataFrame([_label_row(confidence="LOW")])
    config = YoloConversionConfig(
        min_confidence="MEDIUM", drop_low_confidence=False, low_confidence_weight=0.3
    )
    yolo_lines, sidecar = convert_tile_labels(labels, TILE, pixel_size_m=10.0, config=config)

    assert len(yolo_lines) == 1
    assert sidecar.iloc[0]["weight"] == pytest.approx(0.3)


def test_write_tile_yolo_writes_txt_and_parquet(tmp_path: Path):
    labels = pd.DataFrame([_label_row()])
    yolo_lines, sidecar = convert_tile_labels(labels, TILE, pixel_size_m=10.0)

    txt_path, parquet_path = write_tile_yolo(yolo_lines, sidecar, tmp_path / "tile_0")

    assert txt_path.exists()
    assert parquet_path.exists()
    assert txt_path.read_text().strip().startswith("0 ")
    reloaded = pd.read_parquet(parquet_path)
    assert len(reloaded) == 1


def test_write_tile_yolo_handles_empty_tile(tmp_path: Path):
    empty_columns = ["detect_id", "is_fishing", "vessel_length_m", "confidence", "weight"]
    txt_path, parquet_path = write_tile_yolo(
        [], pd.DataFrame(columns=empty_columns), tmp_path / "empty_tile"
    )
    assert txt_path.read_text() == ""
    assert pd.read_parquet(parquet_path).empty
