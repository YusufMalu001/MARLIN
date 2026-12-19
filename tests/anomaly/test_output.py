import json

import geopandas as gpd
import pandas as pd

from marlin.anomaly.output import _COLUMNS, write_anomalies_csv, write_anomalies_geojson
from marlin.anomaly.schemas import AnomalyRecord, AnomalyType


def _records():
    return [
        AnomalyRecord(
            anomaly_type=AnomalyType.LOITERING,
            scene_id="scene1",
            track_id="t1",
            lon=1.0,
            lat=2.0,
            score=0.8,
            confidence=0.9,
            review_recommended=True,
            evidence=["dwell time 3600s within 500m radius"],
            contributing_features={"dwell_time_s": 3600.0},
        ),
        AnomalyRecord(
            anomaly_type=AnomalyType.AIS_UNMATCHED,
            scene_id="scene1",
            det_id="d1",
            lon=None,
            lat=None,
            score=0.4,
            confidence=0.5,
            review_recommended=False,
            evidence=["no AIS candidate within 50000m"],
            contributing_features={"base_score": 0.45},
        ),
    ]


def test_csv_round_trip_has_every_expected_column(tmp_path):
    path = tmp_path / "anomalies.csv"
    write_anomalies_csv(_records(), path)
    df = pd.read_csv(path)
    assert list(df.columns) == list(_COLUMNS)
    assert len(df) == 2


def test_csv_evidence_and_features_round_trip_as_json(tmp_path):
    path = tmp_path / "anomalies.csv"
    write_anomalies_csv(_records(), path)
    df = pd.read_csv(path)
    evidence = json.loads(df.iloc[0]["evidence"])
    assert evidence == ["dwell time 3600s within 500m radius"]
    features = json.loads(df.iloc[0]["contributing_features"])
    assert features == {"dwell_time_s": 3600.0}


def test_geojson_includes_only_located_records(tmp_path):
    path = tmp_path / "anomalies.geojson"
    write_anomalies_geojson(_records(), path)
    gdf = gpd.read_file(path)
    assert len(gdf) == 1  # the det_id=d1 record has no lon/lat
    assert gdf.iloc[0]["track_id"] == "t1"
    assert gdf.iloc[0].geometry.x == 1.0
    assert gdf.iloc[0].geometry.y == 2.0


def test_geojson_properties_cover_expected_fields(tmp_path):
    path = tmp_path / "anomalies.geojson"
    write_anomalies_geojson(_records(), path)
    gdf = gpd.read_file(path)
    for column in _COLUMNS:
        if column in ("lon", "lat"):
            continue  # folded into geometry, not kept as a property
        assert column in gdf.columns


def test_empty_records_produce_empty_csv(tmp_path):
    path = tmp_path / "empty.csv"
    write_anomalies_csv([], path)
    df = pd.read_csv(path)
    assert list(df.columns) == list(_COLUMNS)
    assert len(df) == 0
