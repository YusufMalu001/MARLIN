"""AIS CSV loading, normalized to this module's internal column names.

Real AIS exports use varied column names — e.g. the US Coast Guard / Marine
Cadastre format has MMSI, BaseDateTime, LAT, LON, SOG, COG, Heading, Status,
and Kystverket's (Norway) HAIS export has date_time_utc, longitude, latitude,
course_over_ground, true_heading, speed_over_ground, status — so loading
normalizes via an alias table rather than assuming one schema.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from marlin.ais.schemas import AIS_REQUIRED_COLUMNS

# raw column name (lowercased) -> internal name. Extend as new raw formats
# are encountered; unmapped raw columns are kept as-is (not dropped).
COLUMN_ALIASES: dict[str, str] = {
    "mmsi": "mmsi",
    "basedatetime": "timestamp",
    "datetime": "timestamp",
    "datetimeutc": "timestamp",
    "timestamp": "timestamp",
    "lat": "lat",
    "latitude": "lat",
    "lon": "lon",
    "longitude": "lon",
    "sog": "sog_knots",
    "speedoverground": "sog_knots",
    "cog": "cog_deg",
    "courseoverground": "cog_deg",
    "heading": "heading_deg",
    "trueheading": "heading_deg",
    "status": "nav_status",
    "navstatus": "nav_status",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for col in df.columns:
        key = col.strip().lower().replace("_", "")
        if key in COLUMN_ALIASES:
            rename_map[col] = COLUMN_ALIASES[key]
    return df.rename(columns=rename_map)


def load_ais_csv(path: Path, source: str | None = None) -> pd.DataFrame:
    """Loads one AIS CSV, normalizes its columns, parses `timestamp`, and
    checks the required columns ended up present. Adds a `source` column
    (e.g. the originating file or provider name) when given."""
    df = pd.read_csv(path)
    df = _normalize_columns(df)

    missing = set(AIS_REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"{path}: AIS CSV missing required columns after aliasing: {sorted(missing)}"
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["mmsi"] = df["mmsi"].astype(str)
    if source is not None:
        df["source"] = source
    return df
