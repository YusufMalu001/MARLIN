from marlin.sar.nms import non_max_suppression


def test_nms_keeps_single_candidate():
    result = non_max_suppression([(10, 10, 5.0)], min_distance_px=5.0)
    assert result == [(10, 10, 5.0)]


def test_nms_merges_nearby_candidates_keeping_highest_score():
    candidates = [(10, 10, 5.0), (11, 11, 8.0), (12, 10, 3.0)]
    result = non_max_suppression(candidates, min_distance_px=5.0)
    assert result == [(11, 11, 8.0)]


def test_nms_keeps_far_apart_candidates():
    candidates = [(0, 0, 1.0), (100, 100, 2.0)]
    result = non_max_suppression(candidates, min_distance_px=5.0)
    assert set(result) == {(0, 0, 1.0), (100, 100, 2.0)}


def test_nms_empty_input():
    assert non_max_suppression([], min_distance_px=5.0) == []
