from pathlib import Path

import pandas as pd
import pytest

from marlin.ais.loader import load_ais_csv


def _write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_loads_internal_column_names_directly(tmp_path: Path):
    path = tmp_path / "ais.csv"
    _write_csv(path, [{"mmsi": "123", "timestamp": "2024-01-01T00:00:00Z", "lat": 1.0, "lon": 2.0}])

    df = load_ais_csv(path)

    assert list(df["mmsi"]) == ["123"]
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])


def test_loads_marine_cadastre_style_columns(tmp_path: Path):
    path = tmp_path / "ais.csv"
    _write_csv(
        path,
        [
            {
                "MMSI": 123456789,
                "BaseDateTime": "2024-01-01T00:00:00",
                "LAT": 10.5,
                "LON": -20.3,
                "SOG": 5.2,
                "COG": 90.0,
                "Heading": 91.0,
                "Status": "under way using engine",
            }
        ],
    )

    df = load_ais_csv(path)

    assert df.iloc[0]["mmsi"] == "123456789"
    assert df.iloc[0]["sog_knots"] == 5.2
    assert df.iloc[0]["nav_status"] == "under way using engine"


def test_loads_kystverket_hais_style_columns(tmp_path: Path):
    """Regression test: Kystverket's real Historic AIS (HAIS) export uses
    date_time_utc/longitude/latitude/course_over_ground/true_heading/
    speed_over_ground - none of which matched the alias table before this
    was added, so `timestamp` ended up missing and loading a real HAIS file
    crashed with 'missing required columns'."""
    path = tmp_path / "ais.csv"
    _write_csv(
        path,
        [
            {
                "date_time_utc": "2020-07-18T00:00:06.000Z",
                "mmsi": 259216000,
                "longitude": 5.588937,
                "latitude": 59.138042,
                "status": 0,
                "course_over_ground": 346.50,
                "true_heading": 15,
                "speed_over_ground": 0.30,
            }
        ],
    )

    df = load_ais_csv(path)

    assert df.iloc[0]["mmsi"] == "259216000"
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df.iloc[0]["lat"] == 59.138042
    assert df.iloc[0]["lon"] == 5.588937
    assert df.iloc[0]["sog_knots"] == 0.30
    assert df.iloc[0]["cog_deg"] == 346.50
    assert df.iloc[0]["heading_deg"] == 15


def test_raises_on_missing_required_column(tmp_path: Path):
    path = tmp_path / "ais.csv"
    _write_csv(path, [{"mmsi": "123", "lat": 1.0, "lon": 2.0}])

    with pytest.raises(ValueError, match="missing required columns"):
        load_ais_csv(path)


def test_adds_source_column_when_given(tmp_path: Path):
    path = tmp_path / "ais.csv"
    _write_csv(path, [{"mmsi": "123", "timestamp": "2024-01-01T00:00:00Z", "lat": 1.0, "lon": 2.0}])

    df = load_ais_csv(path, source="test_provider")

    assert df.iloc[0]["source"] == "test_provider"
