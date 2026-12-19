from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml

from marlin.fusion.simulate import PRESETS, generate_scenario
from marlin.pipeline.config import RunConfig
from marlin.pipeline.orchestrator import run_from_scenario


def _small_vessels() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scene_id": ["scene_demo"] * 6,
            "detect_lon": [10.0, 10.01, 10.02, 10.03, 10.04, 10.05],
            "detect_lat": [50.0, 50.01, 50.02, 50.03, 50.04, 50.05],
            "vessel_length_m": [40.0, 80.0, 25.0, 150.0, 60.0, 30.0],
        }
    )


def _config(tmp_path, run_id="pipeline_test") -> tuple[RunConfig, Path]:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"run_id": run_id, "seed": 0, "params": {}}))
    return RunConfig.from_yaml(config_path), config_path


def test_run_from_scenario_writes_every_expected_output(tmp_path):
    vessels = _small_vessels()
    acquisition_time = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
    result = generate_scenario(vessels, acquisition_time, PRESETS["sparse_easy"])

    config, config_path = _config(tmp_path)
    out_dir = tmp_path / "out"

    summary = run_from_scenario(result, config, config_path, out_dir)

    expected_files = [
        "detections.geojson",
        "associations.csv",
        "unmatched.csv",
        "anomalies.csv",
        "anomalies.geojson",
        "run_summary.json",
        "map.html",
        "config.yaml",
    ]
    for name in expected_files:
        assert (out_dir / name).exists(), f"missing {name}"

    assert summary.mode == "demo"
    assert summary.n_detections == len(result.detections)
    assert summary.n_matched + summary.n_ambiguous + summary.n_unmatched == summary.n_detections

    html = (out_dir / "map.html").read_text()
    assert "<html" in html.lower()
    assert len(html) > 1000


def test_run_from_scenario_summary_matches_written_associations(tmp_path):
    vessels = _small_vessels()
    acquisition_time = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
    result = generate_scenario(vessels, acquisition_time, PRESETS["sparse_easy"])
    config, config_path = _config(tmp_path, run_id="pipeline_test_2")
    out_dir = tmp_path / "out2"

    summary = run_from_scenario(result, config, config_path, out_dir)

    associations = pd.read_csv(out_dir / "associations.csv")
    unmatched = pd.read_csv(out_dir / "unmatched.csv")
    assert len(unmatched) == summary.n_unmatched
    assert len(associations) == summary.n_matched + summary.n_ambiguous


def test_run_from_scenario_handles_detections_with_no_acquisition_time(tmp_path):
    """Regression test: a real scene's detections frequently have
    acquisition_time=None (real xView3 scene_ids rarely embed a parseable
    date - see marlin.data.scene_mapping) - this must fall back to now()
    for the AIS-interpolation query_time, not crash with a NaT query_time."""
    vessels = _small_vessels()
    acquisition_time = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
    result = generate_scenario(vessels, acquisition_time, PRESETS["sparse_easy"])
    result.detections["acquisition_time"] = None

    config, config_path = _config(tmp_path, run_id="pipeline_test_no_acq_time")
    out_dir = tmp_path / "out3"

    summary = run_from_scenario(result, config, config_path, out_dir)

    assert summary.n_detections == len(result.detections)
