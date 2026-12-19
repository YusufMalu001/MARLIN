from datetime import UTC, datetime

import pandas as pd

from marlin.eval.real_detections import (
    build_real_detection_bundle,
    match_detections_to_ground_truth,
)
from marlin.fusion.simulate import PRESETS
from marlin.sar.schemas import SARDetection


def _det(
    det_id: str, lon: float, lat: float, acquisition_time: datetime | None = None
) -> SARDetection:
    return SARDetection(
        det_id=det_id,
        scene_id="scene_a",
        detect_scene_row=0,
        detect_scene_column=0,
        lon=lon,
        lat=lat,
        score=0.9,
        acquisition_time=acquisition_time,
    )


def _gt(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["det_id", "lon", "lat"])


def test_match_pairs_each_side_at_most_once_within_gate():
    detections = [_det("real_0", 1.0, 2.0), _det("real_1", 1.5, 2.5)]
    gt_positions = _gt([("gt_0", 1.0001, 2.0001), ("gt_1", 1.5001, 2.5001)])

    matched = match_detections_to_ground_truth(detections, gt_positions, max_gate_m=100.0)

    assert matched == {"real_0": "gt_0", "real_1": "gt_1"}
    assert len(set(matched.values())) == len(matched)


def test_out_of_gate_detection_is_left_unmatched():
    detections = [_det("real_far", 10.0, 20.0)]
    gt_positions = _gt([("gt_0", 1.0, 2.0)])

    matched = match_detections_to_ground_truth(detections, gt_positions, max_gate_m=100.0)

    assert matched == {}


def test_vessel_with_no_nearby_detection_is_left_out_of_match():
    detections = [_det("real_0", 1.0, 2.0)]
    gt_positions = _gt([("gt_0", 1.0001, 2.0001), ("gt_missed", 50.0, 60.0)])

    matched = match_detections_to_ground_truth(detections, gt_positions, max_gate_m=100.0)

    assert matched == {"real_0": "gt_0"}
    assert "gt_missed" not in matched.values()


def test_closer_ground_truth_wins_when_two_detections_compete():
    close = _det("close", 1.0, 2.0)
    far = _det("far", 1.002, 2.002)
    gt_positions = _gt([("gt_0", 1.0, 2.0)])

    matched = match_detections_to_ground_truth([close, far], gt_positions, max_gate_m=500.0)

    assert matched == {"close": "gt_0"}


def test_build_real_detection_bundle_handles_detections_with_no_acquisition_time():
    """Regression test: a real xView3 scene's SARDetections frequently have
    acquisition_time=None (scene IDs rarely encode a parseable date) - this
    must not crash the query-time derivation used for AIS interpolation."""
    real_detections = [_det("real_0", 10.0, 50.0, acquisition_time=None)]
    vessels = pd.DataFrame(
        {
            "scene_id": ["scene_a"] * 2,
            "detect_lon": [10.0, 10.01],
            "detect_lat": [50.0, 50.01],
            "vessel_length_m": [40.0, 60.0],
        }
    )
    acquisition_time = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)

    bundle = build_real_detection_bundle(
        real_detections, vessels, acquisition_time, PRESETS["sparse_easy"], match_gate_m=1000.0
    )

    assert len(bundle.sar_obs) == 1
