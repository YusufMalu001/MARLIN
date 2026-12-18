"""Shared schemas for module B (AIS processing)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

# Internal column names this module works with, however the raw CSV spells
# them (see loader.py's alias table for common raw formats, e.g. the US Coast
# Guard / Marine Cadastre AIS export).
AIS_REQUIRED_COLUMNS = ("mmsi", "timestamp", "lat", "lon")


class InterpolationMethod(StrEnum):
    EXACT = "exact"
    LINEAR = "linear"
    EXTRAPOLATION = "extrapolation"


class AISMessage(BaseModel):
    mmsi: str
    timestamp: datetime
    lat: float
    lon: float
    sog_knots: float | None = None
    cog_deg: float | None = None
    heading_deg: float | None = None
    nav_status: str | None = None
    source: str | None = None


class InterpolatedPosition(BaseModel):
    """A position at a requested time, derived from a track's real messages —
    never ground truth. `method` and `uncertainty_m` are mandatory: see
    CLAUDE.md's rule on never presenting an interpolated point as if measured.
    """

    model_config = ConfigDict(frozen=True)

    mmsi: str
    timestamp: datetime
    lat: float
    lon: float
    method: InterpolationMethod
    uncertainty_m: float
