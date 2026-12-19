from pathlib import Path

from marlin.data.scene_mapping import load_scene_acquisition_times


def test_parses_real_timestamp_from_esa_scenename(tmp_path: Path):
    mapping_csv = tmp_path / "mapping.csv"
    mapping_csv.write_text(
        "ESA_SCENENAME,DATA_PARTITION,XVIEW3_SCENENAME\n"
        "S1A_IW_GRDH_1SDV_20200718T171839_20200718T171908_033512_03E221_2CD4,"
        "train,72dba3e82f782f67t\n"
        "S1B_IW_GRDH_1SDV_20200616T062444_20200616T062509_022055_029DAF_793F,"
        "train,cbe4ad26fe73f118t\n"
    )

    times = load_scene_acquisition_times(mapping_csv)

    assert times["72dba3e82f782f67t"].isoformat() == "2020-07-18T17:18:39+00:00"
    assert times["cbe4ad26fe73f118t"].isoformat() == "2020-06-16T06:24:44+00:00"


def test_skips_rows_with_unparseable_scenename(tmp_path: Path):
    mapping_csv = tmp_path / "mapping.csv"
    mapping_csv.write_text(
        "ESA_SCENENAME,DATA_PARTITION,XVIEW3_SCENENAME\nnot_a_real_name,train,some_scene\n"
    )

    times = load_scene_acquisition_times(mapping_csv)

    assert times == {}
