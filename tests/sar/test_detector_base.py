import pytest

from marlin.sar.detector_base import Detector
from marlin.sar.schemas import SARDetection
from marlin.sar.torchvision_detector import TorchvisionDetector
from marlin.sar.transformer_detector import TransformerDetector


def test_detector_is_abstract():
    with pytest.raises(TypeError):
        Detector()  # type: ignore[abstract]


def test_torchvision_detector_stub_raises():
    with pytest.raises(NotImplementedError):
        TorchvisionDetector()


def test_transformer_detector_stub_raises():
    with pytest.raises(NotImplementedError):
        TransformerDetector()


def test_sardetection_schema_accepts_bbox_fields():
    detection = SARDetection(
        det_id="scene_a_0",
        scene_id="scene_a",
        detect_scene_row=10,
        detect_scene_column=20,
        lon=1.0,
        lat=2.0,
        score=0.9,
        detector="yolo",
        channel="VV+VH",
        bbox_px=(0.0, 0.0, 10.0, 10.0),
        est_length_m=50.0,
        pos_uncertainty_m=20.0,
    )
    assert detection.bbox_px == (0.0, 0.0, 10.0, 10.0)
    assert detection.det_id == "scene_a_0"


def test_sardetection_schema_bbox_fields_optional_for_point_detectors():
    detection = SARDetection(
        scene_id="scene_a",
        detect_scene_row=10,
        detect_scene_column=20,
        lon=1.0,
        lat=2.0,
        score=0.9,
    )
    assert detection.bbox_px is None
    assert detection.est_length_m is None
    assert detection.pos_uncertainty_m is None
    assert detection.det_id is None


def test_sardetection_round_trips_through_dict():
    detection = SARDetection(
        scene_id="scene_a",
        detect_scene_row=10,
        detect_scene_column=20,
        lon=1.0,
        lat=2.0,
        score=0.9,
        bbox_px=(1.0, 2.0, 3.0, 4.0),
    )
    restored = SARDetection.model_validate(detection.model_dump())
    assert restored == detection
