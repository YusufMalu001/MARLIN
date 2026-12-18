"""Cell-averaging CFAR (Constant False Alarm Rate) detection.

A classic SAR ship-detection baseline: a pixel is flagged if it is brighter
than its local background (mean + k * std), where "local background" is a
square ring around the pixel that excludes a small guard window (so the
target's own energy is not averaged into the threshold it has to beat).

This is module A's baseline detector — see CLAUDE.md on torch/ultralytics
coming later; CFAR needs no training data and no GPU, so it unblocks the rest
of the pipeline (tiling -> detection -> association) immediately.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from marlin.sar.schemas import CFARConfig


def _box_sum(array: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * radius + 1
    # uniform_filter gives the local mean; multiplying by the window area
    # recovers the local sum, which is what we need to subtract windows.
    return ndimage.uniform_filter(array, size=size, mode="reflect") * (size * size)


def cfar_threshold(array: np.ndarray, config: CFARConfig) -> np.ndarray:
    """Per-pixel CFAR threshold: local background mean + `threshold_factor` *
    local background std, from a ring window excluding the guard window.

    Simplification: background statistics are computed over the full window
    without masking invalid (land/no-data) pixels — callers should combine the
    result with their own valid-pixel mask (see `detect_candidates`).
    """
    outer_n = (2 * config.background_radius + 1) ** 2
    inner_n = (2 * config.guard_radius + 1) ** 2
    ring_n = outer_n - inner_n
    if ring_n < config.min_background_pixels:
        raise ValueError(
            f"ring has only {ring_n} background pixels, below "
            f"min_background_pixels={config.min_background_pixels}; increase "
            "background_radius or decrease guard_radius"
        )

    outer_sum = _box_sum(array, config.background_radius)
    inner_sum = _box_sum(array, config.guard_radius)
    outer_sq_sum = _box_sum(array**2, config.background_radius)
    inner_sq_sum = _box_sum(array**2, config.guard_radius)

    ring_sum = outer_sum - inner_sum
    ring_sq_sum = outer_sq_sum - inner_sq_sum
    ring_mean = ring_sum / ring_n
    ring_var = np.maximum(ring_sq_sum / ring_n - ring_mean**2, 0.0)

    return ring_mean + config.threshold_factor * np.sqrt(ring_var)


def detect_candidates(
    array: np.ndarray, valid_mask: np.ndarray, config: CFARConfig
) -> list[tuple[int, int, float]]:
    """Returns one (row, col, score) candidate per connected bright region
    above the CFAR threshold, at that region's brightest pixel. `score` is the
    margin by which that pixel exceeds its local threshold."""
    threshold = cfar_threshold(array, config)
    detection_mask = (array > threshold) & valid_mask

    labeled, n_regions = ndimage.label(detection_mask)
    if n_regions == 0:
        return []

    maxima = ndimage.maximum_position(array, labeled, index=range(1, n_regions + 1))
    candidates = []
    for row, col in maxima:
        score = float(array[row, col] - threshold[row, col])
        candidates.append((int(row), int(col), score))
    return candidates
