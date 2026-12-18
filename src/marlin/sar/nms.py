"""Greedy non-max suppression over point detections with scores."""

from __future__ import annotations


def non_max_suppression(
    candidates: list[tuple[int, int, float]], min_distance_px: float
) -> list[tuple[int, int, float]]:
    """Keeps the highest-scoring candidate within any cluster of candidates
    closer together than `min_distance_px`, dropping the rest. CFAR's
    connected-region maxima already dedupe most of this, but adjacent tiles'
    overlap region can still produce near-duplicate detections across tile
    boundaries — this is also used to merge those."""
    ordered = sorted(candidates, key=lambda c: c[2], reverse=True)
    kept: list[tuple[int, int, float]] = []
    min_distance_sq = min_distance_px**2

    for row, col, score in ordered:
        if all((row - kr) ** 2 + (col - kc) ** 2 >= min_distance_sq for kr, kc, _ in kept):
            kept.append((row, col, score))
    return kept


Box = tuple[float, float, float, float]


def _iou(box_a: Box, box_b: Box) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b

    inter_x0, inter_y0 = max(ax0, bx0), max(ay0, by0)
    inter_x1, inter_y1 = min(ax1, bx1), min(ay1, by1)
    inter_w, inter_h = max(0.0, inter_x1 - inter_x0), max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h
    if inter_area == 0.0:
        return 0.0

    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def non_max_suppression_bbox(
    candidates: list[tuple[Box, float]],
    iou_threshold: float,
) -> list[tuple[Box, float]]:
    """Greedy IoU-based NMS over `(bbox_xyxy, score)` candidates, same
    highest-score-first structure as `non_max_suppression` but for bbox
    detectors (YOLO) instead of point detectors (CFAR) — tile-overlap can
    produce near-duplicate boxes of the same vessel from adjacent tiles, which
    this merges, keeping the highest-scoring copy."""
    ordered = sorted(candidates, key=lambda c: c[1], reverse=True)
    kept: list[tuple[Box, float]] = []
    for box, score in ordered:
        if all(_iou(box, kept_box) < iou_threshold for kept_box, _ in kept):
            kept.append((box, score))
    return kept
