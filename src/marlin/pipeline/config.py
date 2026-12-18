"""Shared run-configuration schema.

Every experiment is driven by one of these, loaded from a YAML file in configs/,
together with a fixed random seed. See CLAUDE.md: "Experiment discipline".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class RunConfig(BaseModel):
    """The config for a single experiment run.

    `run_id` identifies the run and names its output directory, `outputs/<run_id>/`.
    """

    run_id: str
    seed: int
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RunConfig:
        with Path(path).open() as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)

    def output_dir(self, outputs_root: str | Path = "outputs") -> Path:
        return Path(outputs_root) / self.run_id
