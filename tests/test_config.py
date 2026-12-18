from pathlib import Path

import pytest
import yaml

from marlin.pipeline.config import RunConfig


def test_from_yaml_round_trip(tmp_path: Path):
    config_path = tmp_path / "run.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "run_id": "test_run_001",
                "seed": 42,
                "description": "unit test run",
                "params": {"threshold": 0.5},
            }
        )
    )

    config = RunConfig.from_yaml(config_path)

    assert config.run_id == "test_run_001"
    assert config.seed == 42
    assert config.params["threshold"] == 0.5


def test_output_dir_uses_run_id():
    config = RunConfig(run_id="abc123", seed=0)
    assert config.output_dir("outputs") == Path("outputs/abc123")


def test_missing_required_field_raises(tmp_path: Path):
    config_path = tmp_path / "bad.yaml"
    config_path.write_text(yaml.safe_dump({"seed": 1}))

    with pytest.raises(ValueError):
        RunConfig.from_yaml(config_path)
