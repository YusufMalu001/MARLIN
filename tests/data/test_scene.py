from pathlib import Path

import pytest

from marlin.data.scene import XView3Scene
from marlin.data.synthetic import generate_synthetic_scene


def _make_scene(tmp_path: Path, scene_id: str = "RS2_20190926_test") -> XView3Scene:
    generate_synthetic_scene(tmp_path, scene_id, height=64, width=96, n_vessels=3, seed=0)
    return XView3Scene.open(tmp_path, scene_id)


def test_open_reads_geo_metadata(tmp_path: Path):
    scene = _make_scene(tmp_path)

    assert scene.width == 96
    assert scene.height == 64
    assert scene.crs is not None
    assert "VV" in scene.available_channels
    assert "wind_quality" not in scene.available_channels  # not generated synthetically


def test_acquisition_dt_parsed_from_scene_id(tmp_path: Path):
    scene = _make_scene(tmp_path, scene_id="RS2_20190926_123456")
    assert scene.acquisition_dt is not None
    assert scene.acquisition_dt.year == 2019
    assert scene.acquisition_dt.month == 9
    assert scene.acquisition_dt.day == 26


def test_acquisition_dt_none_when_unparseable(tmp_path: Path):
    scene = _make_scene(tmp_path, scene_id="no_date_here")
    assert scene.acquisition_dt is None


def test_acquisition_dt_uses_mapping_csv_when_scene_id_unparseable(tmp_path: Path):
    """Regression test: a real xView3 scene_id (opaque hex-like, no embedded
    date) should get its real acquisition time from the official mapping
    file, not fall back to None."""
    scene_id = "72dba3e82f782f67t"
    generate_synthetic_scene(tmp_path, scene_id, height=64, width=96, n_vessels=3, seed=0)
    mapping_csv = tmp_path / "ESA_xView3_sceneName_mapping.csv"
    mapping_csv.write_text(
        "ESA_SCENENAME,DATA_PARTITION,XVIEW3_SCENENAME\n"
        "S1A_IW_GRDH_1SDV_20200718T171839_20200718T171908_033512_03E221_2CD4,"
        f"train,{scene_id}\n"
    )

    scene = XView3Scene.open(tmp_path, scene_id, mapping_csv=mapping_csv)

    assert scene.acquisition_dt is not None
    assert scene.acquisition_dt.isoformat() == "2020-07-18T17:18:39+00:00"


def test_acquisition_dt_falls_back_when_scene_id_not_in_mapping(tmp_path: Path):
    scene_id = "unknown_scene_id"
    generate_synthetic_scene(tmp_path, scene_id, height=64, width=96, n_vessels=3, seed=0)
    mapping_csv = tmp_path / "ESA_xView3_sceneName_mapping.csv"
    mapping_csv.write_text("ESA_SCENENAME,DATA_PARTITION,XVIEW3_SCENENAME\n")

    scene = XView3Scene.open(tmp_path, scene_id, mapping_csv=mapping_csv)

    assert scene.acquisition_dt is None


def test_read_window_returns_correct_shape(tmp_path: Path):
    scene = _make_scene(tmp_path)
    window = scene.read_window("VV", row_off=4, col_off=8, height=10, width=20)
    assert window.shape == (10, 20)


def test_pixel_lonlat_round_trip(tmp_path: Path):
    scene = _make_scene(tmp_path)
    row, col = 30.0, 50.0

    lon, lat = scene.pixel_to_lonlat(row, col)
    round_trip_row, round_trip_col = scene.lonlat_to_pixel(lon, lat)

    assert round_trip_row == pytest.approx(row, abs=1e-6)
    assert round_trip_col == pytest.approx(col, abs=1e-6)


def test_pixel_size_m_matches_synthetic_generator(tmp_path: Path):
    scene = _make_scene(tmp_path)
    assert scene.pixel_size_m == 10.0
