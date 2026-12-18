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
