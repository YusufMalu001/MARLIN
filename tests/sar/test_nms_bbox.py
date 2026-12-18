from marlin.sar.nms import non_max_suppression_bbox


def test_keeps_non_overlapping_boxes():
    candidates = [
        ((0, 0, 10, 10), 0.9),
        ((100, 100, 110, 110), 0.8),
    ]
    kept = non_max_suppression_bbox(candidates, iou_threshold=0.3)
    assert len(kept) == 2


def test_drops_lower_scoring_overlapping_box():
    candidates = [
        ((0, 0, 10, 10), 0.9),
        ((1, 1, 11, 11), 0.5),
    ]
    kept = non_max_suppression_bbox(candidates, iou_threshold=0.3)
    assert len(kept) == 1
    assert kept[0][1] == 0.9


def test_tile_overlap_duplicate_merge():
    """Mirrors the real use case: the same vessel detected in two adjacent,
    overlapping tiles produces two near-identical scene-coordinate boxes."""
    tile_a_detection = ((500, 500, 520, 520), 0.95)
    tile_b_detection_same_vessel = ((503, 502, 523, 522), 0.80)
    distinct_vessel = ((2000, 2000, 2020, 2020), 0.70)

    kept = non_max_suppression_bbox(
        [tile_a_detection, tile_b_detection_same_vessel, distinct_vessel],
        iou_threshold=0.3,
    )

    assert len(kept) == 2
    kept_scores = {score for _, score in kept}
    assert kept_scores == {0.95, 0.70}


def test_iou_threshold_controls_merge_aggressiveness():
    # intersection = 6x10 = 60, each box area = 100, union = 140, IoU = 60/140 ~= 0.43
    candidates = [
        ((0, 0, 10, 10), 0.9),
        ((4, 0, 14, 10), 0.5),
    ]
    assert len(non_max_suppression_bbox(candidates, iou_threshold=0.5)) == 2
    assert len(non_max_suppression_bbox(candidates, iou_threshold=0.3)) == 1


def test_empty_input_returns_empty():
    assert non_max_suppression_bbox([], iou_threshold=0.3) == []
