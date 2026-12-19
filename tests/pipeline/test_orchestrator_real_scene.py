from pathlib import Path

import pytest
import yaml

from marlin.pipeline.config import RunConfig
from marlin.pipeline.orchestrator import run_from_real_scene


def _config(tmp_path) -> tuple[RunConfig, Path]:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"run_id": "real_scene_test", "seed": 0, "params": {}}))
    return RunConfig.from_yaml(config_path), config_path


def test_run_from_real_scene_without_ais_path_raises_clear_error(tmp_path):
    config, config_path = _config(tmp_path)

    with pytest.raises(FileNotFoundError, match="marlin run requires a real AIS CSV"):
        run_from_real_scene(
            scene_id="scene_a",
            split="validation",
            ais_path=None,
            config=config,
            config_path=config_path,
            out_dir=tmp_path / "out",
        )


def test_run_from_real_scene_with_missing_ais_file_raises_clear_error(tmp_path):
    config, config_path = _config(tmp_path)
    missing_ais = tmp_path / "does_not_exist.csv"

    with pytest.raises(FileNotFoundError, match="AIS file not found"):
        run_from_real_scene(
            scene_id="scene_a",
            split="validation",
            ais_path=missing_ais,
            config=config,
            config_path=config_path,
            out_dir=tmp_path / "out",
        )
