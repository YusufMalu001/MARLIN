"""Shared schemas for module A (SAR vessel detection)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class CFARConfig(BaseModel):
    """Cell-averaging CFAR parameters.

    Background statistics are computed over a square ring: an outer window of
    half-size `background_radius`, minus an inner "guard" window of half-size
    `guard_radius` (excluded so the target's own energy doesn't pollute the
    background estimate it's compared against).
    """

    guard_radius: int = 2
    background_radius: int = 10
    # 3.0 (a common CFAR "k" in textbook examples) produces hundreds of false
    # alarms per scene at xView3 scale: a 600x600 tile has ~360k pixels, and
    # even a per-pixel false-alarm probability of ~0.1% adds up across all of
    # them. 5.0 was the smallest factor that gave 0 false positives against
    # the synthetic sanity scene in scripts/run_sar_baseline_sanity.py — see
    # PROGRESS.md for the actual sweep this was measured from.
    threshold_factor: float = 5.0
    min_background_pixels: int = 20


class NMSConfig(BaseModel):
    min_distance_px: float = 5.0


class SARDetection(BaseModel):
    model_config = ConfigDict(frozen=True)

    scene_id: str
    detect_scene_row: int
    detect_scene_column: int
    lon: float
    lat: float
    score: float
    detector: str = "cfar"
    channel: str = "VV"
