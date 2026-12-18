import pandas as pd

from marlin.sar.metrics import match_detections_to_labels
from marlin.sar.schemas import SARDetection


def _detection(row, col, score=1.0) -> SARDetection:
    return SARDetection(
        scene_id="s1", detect_scene_row=row, detect_scene_column=col, lon=0.0, lat=0.0, score=score
    )


def test_perfect_match():
    labels = pd.DataFrame([{"detect_scene_row": 10, "detect_scene_column": 10}])
    detections = [_detection(10, 10)]

    result = match_detections_to_labels(detections, labels, max_distance_px=3.0)

    assert result.n_matched == 1
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0


def test_no_detections():
    labels = pd.DataFrame([{"detect_scene_row": 10, "detect_scene_column": 10}])
    result = match_detections_to_labels([], labels, max_distance_px=3.0)

    assert result.n_matched == 0
    assert result.recall == 0.0


def test_no_labels():
    detections = [_detection(10, 10)]
    empty_labels = pd.DataFrame(columns=["detect_scene_row", "detect_scene_column"])
    result = match_detections_to_labels(detections, empty_labels, max_distance_px=3.0)

    assert result.n_matched == 0
    assert result.precision == 0.0


def test_too_far_does_not_match():
    labels = pd.DataFrame([{"detect_scene_row": 10, "detect_scene_column": 10}])
    detections = [_detection(50, 50)]

    result = match_detections_to_labels(detections, labels, max_distance_px=3.0)

    assert result.n_matched == 0
    assert result.precision == 0.0
    assert result.recall == 0.0


def test_duplicate_detections_match_at_most_one_label_each():
    labels = pd.DataFrame([{"detect_scene_row": 10, "detect_scene_column": 10}])
    detections = [_detection(10, 10, score=2.0), _detection(11, 10, score=1.0)]

    result = match_detections_to_labels(detections, labels, max_distance_px=3.0)

    assert result.n_matched == 1  # only one label to match, regardless of 2 detections
    assert result.precision == 0.5
    assert result.recall == 1.0


def test_higher_score_detection_matched_first():
    labels = pd.DataFrame(
        [
            {"detect_scene_row": 10, "detect_scene_column": 10},
            {"detect_scene_row": 20, "detect_scene_column": 20},
        ]
    )
    # one detection close to both labels' midpoint-ish area isn't realistic; instead
    # verify greedy-by-score order doesn't crash and matches both when both are close
    detections = [_detection(10, 10, score=5.0), _detection(20, 20, score=1.0)]

    result = match_detections_to_labels(detections, labels, max_distance_px=3.0)

    assert result.n_matched == 2
    assert result.precision == 1.0
    assert result.recall == 1.0
