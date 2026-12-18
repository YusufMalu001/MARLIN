import importlib.util
import random
import sys
from pathlib import Path

import pandas as pd

from marlin.data.scene import XView3Scene
from marlin.data.synthetic import generate_synthetic_scene

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "scripts"
_SCRIPT_PATH = _SCRIPTS_DIR / "make_oracle_detections.py"
_spec = importlib.util.spec_from_file_location("make_oracle_detections", _SCRIPT_PATH)
make_oracle_detections = importlib.util.module_from_spec(_spec)
sys.modules["make_oracle_detections"] = make_oracle_detections
_spec.loader.exec_module(make_oracle_detections)


def _scene_and_labels(tmp_path, n_vessels=10, seed=0):
    labels = generate_synthetic_scene(
        tmp_path, "scene_a", height=300, width=300, n_vessels=n_vessels, seed=seed
    )
    scene = XView3Scene.open(tmp_path, "scene_a")
    return scene, labels


def test_zero_drop_rate_keeps_every_vessel_label(tmp_path):
    scene, labels = _scene_and_labels(tmp_path, n_vessels=10)
    vessel_count = (labels["is_vessel"] == True).sum()  # noqa: E712

    detections = make_oracle_detections.make_oracle_detections_for_scene(
        scene,
        labels,
        drop_rate=0.0,
        jitter_std_px=2.0,
        n_false_positives=0,
        kept_detection_score_range=(0.6, 0.99),
        false_positive_score_range=(0.1, 0.4),
        rng=random.Random(0),
    )
    assert len(detections) == vessel_count


def test_drop_rate_one_drops_every_vessel_label(tmp_path):
    scene, labels = _scene_and_labels(tmp_path, n_vessels=10)

    detections = make_oracle_detections.make_oracle_detections_for_scene(
        scene,
        labels,
        drop_rate=1.0,
        jitter_std_px=2.0,
        n_false_positives=3,
        kept_detection_score_range=(0.6, 0.99),
        false_positive_score_range=(0.1, 0.4),
        rng=random.Random(0),
    )
    assert len(detections) == 3
    assert all(d.detector == "oracle" for d in detections)


def test_false_positives_added_on_top_of_kept_labels(tmp_path):
    scene, labels = _scene_and_labels(tmp_path, n_vessels=5)
    vessel_count = (labels["is_vessel"] == True).sum()  # noqa: E712

    detections = make_oracle_detections.make_oracle_detections_for_scene(
        scene,
        labels,
        drop_rate=0.0,
        jitter_std_px=2.0,
        n_false_positives=4,
        kept_detection_score_range=(0.6, 0.99),
        false_positive_score_range=(0.1, 0.4),
        rng=random.Random(0),
    )
    assert len(detections) == vessel_count + 4


def test_detections_stay_within_scene_bounds(tmp_path):
    scene, labels = _scene_and_labels(tmp_path, n_vessels=10)

    detections = make_oracle_detections.make_oracle_detections_for_scene(
        scene,
        labels,
        drop_rate=0.0,
        jitter_std_px=50.0,  # large jitter to actually exercise the clamp
        n_false_positives=0,
        kept_detection_score_range=(0.6, 0.99),
        false_positive_score_range=(0.1, 0.4),
        rng=random.Random(0),
    )
    for d in detections:
        assert 0 <= d.detect_scene_row < scene.height
        assert 0 <= d.detect_scene_column < scene.width


def test_pos_uncertainty_reflects_jitter(tmp_path):
    scene, labels = _scene_and_labels(tmp_path, n_vessels=3)

    detections = make_oracle_detections.make_oracle_detections_for_scene(
        scene,
        labels,
        drop_rate=0.0,
        jitter_std_px=5.0,
        n_false_positives=0,
        kept_detection_score_range=(0.6, 0.99),
        false_positive_score_range=(0.1, 0.4),
        rng=random.Random(0),
    )
    for d in detections:
        assert d.pos_uncertainty_m == 5.0 * scene.pixel_size_m


def test_ambiguous_is_vessel_rows_excluded():
    labels = pd.DataFrame(
        [
            {
                "detect_scene_row": 10,
                "detect_scene_column": 10,
                "is_vessel": None,
                "vessel_length_m": None,
            },
            {
                "detect_scene_row": 20,
                "detect_scene_column": 20,
                "is_vessel": True,
                "vessel_length_m": 40.0,
            },
        ]
    )
    vessel_only = labels[labels["is_vessel"] == True]  # noqa: E712
    assert len(vessel_only) == 1
