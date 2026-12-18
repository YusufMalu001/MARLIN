import numpy as np
import pytest

from marlin.sar.cfar import cfar_threshold, detect_candidates
from marlin.sar.schemas import CFARConfig


def _clutter_with_target(
    shape=(80, 80), target=(40, 40), boost=20.0, seed=0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    array = rng.normal(loc=-20.0, scale=2.0, size=shape).astype("float32")
    array[target] += boost
    return array


def test_cfar_threshold_rejects_too_small_ring():
    config = CFARConfig(guard_radius=5, background_radius=5, min_background_pixels=1)
    with pytest.raises(ValueError, match="background pixels"):
        cfar_threshold(np.zeros((20, 20), dtype="float32"), config)


def test_cfar_threshold_shape_matches_input():
    array = _clutter_with_target()
    threshold = cfar_threshold(array, CFARConfig())
    assert threshold.shape == array.shape


def test_detect_candidates_finds_injected_target():
    array = _clutter_with_target(target=(40, 40), boost=20.0)
    valid_mask = np.ones_like(array, dtype=bool)
    config = CFARConfig(guard_radius=2, background_radius=10, threshold_factor=3.0)

    candidates = detect_candidates(array, valid_mask, config)

    assert len(candidates) >= 1
    rows_cols = [(r, c) for r, c, _ in candidates]
    assert any(abs(r - 40) <= 1 and abs(c - 40) <= 1 for r, c in rows_cols)


def test_detect_candidates_no_targets_in_flat_clutter():
    rng = np.random.default_rng(1)
    array = rng.normal(loc=-20.0, scale=0.5, size=(80, 80)).astype("float32")
    valid_mask = np.ones_like(array, dtype=bool)
    config = CFARConfig(threshold_factor=6.0)  # high factor: clutter alone shouldn't fire

    candidates = detect_candidates(array, valid_mask, config)
    assert len(candidates) == 0


def test_detect_candidates_respects_invalid_mask():
    array = _clutter_with_target(target=(40, 40), boost=20.0)
    valid_mask = np.ones_like(array, dtype=bool)
    valid_mask[40, 40] = False  # mask out the target pixel itself
    config = CFARConfig()

    candidates = detect_candidates(array, valid_mask, config)
    assert all((r, c) != (40, 40) for r, c, _ in candidates)
