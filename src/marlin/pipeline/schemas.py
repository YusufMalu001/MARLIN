"""Shared schema for an end-to-end pipeline run's summary."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class RunSummary(BaseModel):
    """A single-glance recap of one `marlin run`/`marlin demo` invocation,
    written to `run_summary.json` alongside the run's other outputs."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    scene_id: str
    mode: str  # "real" or "demo"
    n_detections: int
    n_tracks: int
    n_matched: int
    n_unmatched: int
    n_ambiguous: int
    n_anomalies_by_category: dict[str, int]
    generated_at: datetime
