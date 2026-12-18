"""Greedy nearest-neighbor matching between SAR detections and ground-truth
labels, and the precision/recall/F1 that come out of it.

This is a detector sanity check, not xView3's official scoring metric (which
also weighs close/shore detections and classification correctness
differently) — that belongs in `marlin.eval` once that module exists.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from marlin.sar.schemas import SARDetection


@dataclass(frozen=True)
class MatchResult:
    n_detections: int
    n_labels: int
    n_matched: int
    precision: float
    recall: float
    f1: float


def match_detections_to_labels(
    detections: list[SARDetection], labels: pd.DataFrame, max_distance_px: float
) -> MatchResult:
    """Greedily pairs each detection with its nearest unmatched label within
    `max_distance_px` (in scene pixels), highest-scoring detection first."""
    n_detections = len(detections)
    n_labels = len(labels)

    if n_detections == 0 or n_labels == 0:
        precision = 0.0 if n_detections else (1.0 if n_labels == 0 else 0.0)
        recall = 0.0 if n_labels else 1.0
        return MatchResult(n_detections, n_labels, 0, precision, recall, 0.0)

    max_distance_sq = max_distance_px**2
    unmatched_label_idx = set(labels.index)
    n_matched = 0

    for detection in sorted(detections, key=lambda d: d.score, reverse=True):
        best_idx, best_dist_sq = None, None
        for idx in unmatched_label_idx:
            label = labels.loc[idx]
            dist_sq = (detection.detect_scene_row - label["detect_scene_row"]) ** 2 + (
                detection.detect_scene_column - label["detect_scene_column"]
            ) ** 2
            if dist_sq <= max_distance_sq and (best_dist_sq is None or dist_sq < best_dist_sq):
                best_idx, best_dist_sq = idx, dist_sq
        if best_idx is not None:
            n_matched += 1
            unmatched_label_idx.discard(best_idx)

    precision = n_matched / n_detections
    recall = n_matched / n_labels
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    return MatchResult(n_detections, n_labels, n_matched, precision, recall, f1)
