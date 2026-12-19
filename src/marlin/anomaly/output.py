"""GeoJSON/CSV writers for `AnomalyRecord` lists - generalizes the inline
GeoDataFrame pattern `scripts/detect_scene.py` already uses for detections
(build a plain DataFrame, wrap it in a `geopandas.GeoDataFrame` with a
`shapely.Point` geometry column, write via `to_file(driver="GeoJSON")`) into
the first reusable helper of its kind in the repo. `marlin.pipeline`'s
end-to-end CLI reuses these directly for `anomalies.geojson`/`.csv`.

A record with no `lon`/`lat` (should not happen in practice - every
category sets a position from its detection/track - but not structurally
guaranteed by the schema) is skipped from the GeoJSON (no geometry to give
it) with its full data still in the CSV.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely import Point

from marlin.anomaly.schemas import AnomalyRecord

_COLUMNS = (
    "anomaly_type",
    "scene_id",
    "det_id",
    "track_id",
    "time",
    "lon",
    "lat",
    "score",
    "confidence",
    "review_recommended",
    "evidence",
    "contributing_features",
)


def _records_to_dataframe(records: list[AnomalyRecord]) -> pd.DataFrame:
    rows = []
    for record in records:
        rows.append(
            {
                "anomaly_type": record.anomaly_type.value,
                "scene_id": record.scene_id,
                "det_id": record.det_id,
                "track_id": record.track_id,
                "time": record.time.isoformat() if record.time else None,
                "lon": record.lon,
                "lat": record.lat,
                "score": record.score,
                "confidence": record.confidence,
                "review_recommended": record.review_recommended,
                "evidence": json.dumps(record.evidence),
                "contributing_features": json.dumps(record.contributing_features),
            }
        )
    return pd.DataFrame(rows, columns=list(_COLUMNS))


def write_anomalies_csv(records: list[AnomalyRecord], path: str | Path) -> None:
    _records_to_dataframe(records).to_csv(path, index=False)


def write_anomalies_geojson(records: list[AnomalyRecord], path: str | Path) -> None:
    df = _records_to_dataframe(records)
    has_position = df["lon"].notna() & df["lat"].notna()
    located = df[has_position]
    geometry = [Point(row.lon, row.lat) for row in located.itertuples()]
    gdf = gpd.GeoDataFrame(located, geometry=geometry, crs="EPSG:4326")
    gdf.to_file(path, driver="GeoJSON")
