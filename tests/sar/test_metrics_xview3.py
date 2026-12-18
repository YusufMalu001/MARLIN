import pandas as pd

from marlin.sar.metrics_xview3 import SCORER_NAME, evaluate_xview3_style
from marlin.sar.schemas import SARDetection


def _detection(lat: float, lon: float, score: float) -> SARDetection:
    return SARDetection(
        scene_id="scene_a",
        detect_scene_row=0,
        detect_scene_column=0,
        lon=lon,
        lat=lat,
        score=score,
    )


def _labels(rows: list[tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"detect_lat": lat, "detect_lon": lon} for lat, lon in rows]
    )


def test_perfect_match_gives_precision_recall_one():
    labels = _labels([(10.0, 20.0), (11.0, 21.0)])
    detections = [
        _detection(10.0, 20.0, 0.9),
        _detection(11.0, 21.0, 0.8),
    ]

    result = evaluate_xview3_style(
        detections, labels, confidence_grid=[0.5], match_max_distance_m=1000.0
    )

    assert result.scorer == SCORER_NAME
    assert result.thresholds[0].precision == 1.0
    assert result.thresholds[0].recall == 1.0
    assert result.thresholds[0].f1 == 1.0


def test_higher_threshold_drops_low_confidence_false_positive():
    labels = _labels([(10.0, 20.0)])
    detections = [
        _detection(10.0, 20.0, 0.9),
        _detection(50.0, 60.0, 0.2),  # far away, no matching label
    ]

    result = evaluate_xview3_style(
        detections, labels, confidence_grid=[0.1, 0.5], match_max_distance_m=1000.0
    )

    low_threshold = next(t for t in result.thresholds if t.confidence_threshold == 0.1)
    high_threshold = next(t for t in result.thresholds if t.confidence_threshold == 0.5)
    assert low_threshold.precision < high_threshold.precision
    assert high_threshold.precision == 1.0


def test_no_labels_gives_zero_recall_not_error():
    labels = _labels([])
    detections = [_detection(10.0, 20.0, 0.9)]

    result = evaluate_xview3_style(
        detections, labels, confidence_grid=[0.5], match_max_distance_m=1000.0
    )
    assert result.n_labels == 0
    assert result.thresholds[0].recall == 0.0


def test_no_detections_gives_zero_precision_not_error():
    labels = _labels([(10.0, 20.0)])
    detections: list[SARDetection] = []

    result = evaluate_xview3_style(
        detections, labels, confidence_grid=[0.5], match_max_distance_m=1000.0
    )
    assert result.thresholds[0].precision == 0.0
    assert result.thresholds[0].recall == 0.0


def test_average_precision_between_zero_and_one():
    labels = _labels([(10.0, 20.0), (11.0, 21.0), (12.0, 22.0)])
    detections = [
        _detection(10.0, 20.0, 0.9),
        _detection(11.0, 21.0, 0.6),
        _detection(50.0, 60.0, 0.3),
    ]

    result = evaluate_xview3_style(
        detections, labels, confidence_grid=[0.2, 0.5, 0.8], match_max_distance_m=1000.0
    )
    assert 0.0 <= result.average_precision <= 1.0
