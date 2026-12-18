"""An xView3-style *approximation* of the official detection scoring metric.

This is explicitly NOT a reproduction of xView3's real scorer, which also
applies shore-distance-dependent matching tolerance and separate
fishing/vessel-length sub-metrics. This module only does: match detections to
labels by geographic distance (within `match_max_distance_m`), sweep a
confidence threshold grid, and report precision/recall/F1 per threshold plus
an approximate AP (area under the resulting PR curve). Every output this
module produces is tagged `"scorer": "xview3_style_approximation"` so it is
never mistaken for an official score.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from marlin.ais.geo import haversine_distance_m
from marlin.sar.schemas import SARDetection

SCORER_NAME = "xview3_style_approximation"
SCORER_DIFFERENCES = (
    "No shoreline-distance-dependent matching tolerance (the real xView3 scorer "
    "relaxes/tightens the match distance near the coast); no separate "
    "fishing-vessel or vessel-length sub-metrics; this is a single "
    "all-vessels precision/recall/F1/AP computed at a single fixed distance "
    "threshold swept only over confidence."
)


@dataclass(frozen=True)
class ThresholdResult:
    confidence_threshold: float
    n_detections: int
    n_matched: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class XView3ApproxMetrics:
    scorer: str
    scorer_differences: str
    match_max_distance_m: float
    n_labels: int
    thresholds: list[ThresholdResult]
    average_precision: float


def _match_count(
    detections: list[SARDetection], labels: pd.DataFrame, max_distance_m: float
) -> int:
    """Greedily matches each detection (highest score first) to its nearest
    unmatched label within `max_distance_m`, by true geographic distance."""
    unmatched_label_idx = set(labels.index)
    n_matched = 0

    for detection in sorted(detections, key=lambda d: d.score, reverse=True):
        best_idx, best_dist = None, None
        for idx in unmatched_label_idx:
            label = labels.loc[idx]
            dist = haversine_distance_m(
                detection.lat, detection.lon, label["detect_lat"], label["detect_lon"]
            )
            if dist <= max_distance_m and (best_dist is None or dist < best_dist):
                best_idx, best_dist = idx, dist
        if best_idx is not None:
            n_matched += 1
            unmatched_label_idx.discard(best_idx)

    return n_matched


def evaluate_xview3_style(
    detections: list[SARDetection],
    labels: pd.DataFrame,
    confidence_grid: list[float],
    match_max_distance_m: float,
) -> XView3ApproxMetrics:
    """Sweeps `confidence_grid`, scoring only detections at or above each
    threshold against `labels` (expects `detect_lat`/`detect_lon` columns)."""
    n_labels = len(labels)
    thresholds: list[ThresholdResult] = []

    for threshold in sorted(confidence_grid):
        kept = [d for d in detections if d.score >= threshold]
        n_matched = _match_count(kept, labels, match_max_distance_m) if kept and n_labels else 0

        precision = n_matched / len(kept) if kept else 0.0
        recall = n_matched / n_labels if n_labels else 0.0
        f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
        thresholds.append(ThresholdResult(threshold, len(kept), n_matched, precision, recall, f1))

    average_precision = _approximate_ap(thresholds)

    return XView3ApproxMetrics(
        scorer=SCORER_NAME,
        scorer_differences=SCORER_DIFFERENCES,
        match_max_distance_m=match_max_distance_m,
        n_labels=n_labels,
        thresholds=thresholds,
        average_precision=average_precision,
    )


def _approximate_ap(thresholds: list[ThresholdResult]) -> float:
    """Trapezoidal area under the (recall, precision) curve traced out by
    `thresholds`, ordered by recall ascending. An approximation of AP, not
    the official xView3 (or COCO) AP computation."""
    if not thresholds:
        return 0.0
    points = sorted({(t.recall, t.precision) for t in thresholds})
    if len(points) == 1:
        return points[0][1]

    area = 0.0
    for (r0, p0), (r1, p1) in zip(points, points[1:]):  # noqa: B905 - intentionally unequal length
        area += (r1 - r0) * (p0 + p1) / 2
    return area
