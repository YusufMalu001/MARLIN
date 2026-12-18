"""Adapts 2-channel SAR imagery (VV, VH) to a 3-channel uint8 image so
pretrained (RGB-trained) YOLO weights still load and transfer-learn sensibly.

The third channel is a VV/VH ratio proxy (in dB, `vv_db - vh_db`), which is
set to zero wherever VH is unavailable (not-a-number / masked), per the
"VV, VH, and VV/VH-or-zeros" adapter design. This exact function is used both
when building the training image tiles (`marlin.data.yolo`) and at inference
time (`marlin.sar.yolo_detector`), so training and inference preprocessing
never drift apart.
"""

from __future__ import annotations

import numpy as np

from marlin.data.tiling import DEFAULT_DB_CLIP_MAX, DEFAULT_DB_CLIP_MIN, normalize_db

DEFAULT_RATIO_CLIP_MIN = 0.0
DEFAULT_RATIO_CLIP_MAX = 20.0


def sar_to_three_channel_uint8(
    vv_db: np.ndarray,
    vh_db: np.ndarray,
    *,
    vv_clip: tuple[float, float] = (DEFAULT_DB_CLIP_MIN, DEFAULT_DB_CLIP_MAX),
    vh_clip: tuple[float, float] = (DEFAULT_DB_CLIP_MIN, DEFAULT_DB_CLIP_MAX),
    ratio_clip: tuple[float, float] = (DEFAULT_RATIO_CLIP_MIN, DEFAULT_RATIO_CLIP_MAX),
) -> np.ndarray:
    """Stacks `(VV, VH, VV/VH-ratio-or-zero)` into an `(H, W, 3)` uint8 image.

    `vv_db`/`vh_db` must be the same shape. A VH pixel is treated as
    unavailable where it is non-finite (NaN/inf) — both the VH channel and the
    ratio channel are set to 0 there, never interpolated or guessed.
    """
    if vv_db.shape != vh_db.shape:
        raise ValueError(f"vv_db {vv_db.shape} and vh_db {vh_db.shape} must match")

    vh_valid = np.isfinite(vh_db)
    vv_safe = np.nan_to_num(vv_db, nan=vv_clip[0], posinf=vv_clip[1], neginf=vv_clip[0])

    vv_norm = normalize_db(vv_safe, *vv_clip)

    vh_safe = np.where(vh_valid, vh_db, vh_clip[0])
    vh_norm = np.where(vh_valid, normalize_db(vh_safe, *vh_clip), 0.0)

    ratio_db = vv_safe - vh_safe
    ratio_norm = np.where(vh_valid, normalize_db(ratio_db, *ratio_clip), 0.0)

    stacked = np.stack([vv_norm, vh_norm, ratio_norm], axis=-1)
    return (np.clip(stacked, 0.0, 1.0) * 255).astype(np.uint8)
