"""Deterministic subset selection within the official splits.

We never touch which scene belongs to which official split (see labels.py).
This module only picks a small, seeded, reproducible subset of scene_ids from
within each official split, favoring a mix of sparse and dense scenes.
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import yaml

from marlin.data.schemas import Split, SubsetConfig

_SPLIT_SIZE_FIELDS: dict[Split, str] = {
    "train": "n_train",
    "validation": "n_val",
    "test": "n_test",
}


def _vessel_counts_by_scene(labels: pd.DataFrame, split: Split) -> pd.Series:
    split_labels = labels.loc[labels["split"] == split]
    return split_labels.groupby("scene_id").size()


def select_subset(labels: pd.DataFrame, config: SubsetConfig) -> dict[str, list[str]]:
    """Picks `config.n_<split>` scene_ids per official split, deterministically
    from `config.seed`, preferring a mix of sparse/dense scenes (split at the
    per-split median detection count). If a split has fewer scenes than
    requested, every scene_id in that split is kept.

    Returns `{split: [scene_id, ...]}` with scene_ids sorted within each split.
    """
    rng = random.Random(config.seed)
    result: dict[str, list[str]] = {}

    for split, size_field in _SPLIT_SIZE_FIELDS.items():
        n_requested = getattr(config, size_field)
        counts = _vessel_counts_by_scene(labels, split)
        scene_ids = sorted(counts.index)

        if len(scene_ids) <= n_requested:
            result[split] = scene_ids
            continue

        median = counts.median()
        sparse = sorted(s for s in scene_ids if counts[s] <= median)
        dense = sorted(s for s in scene_ids if counts[s] > median)
        n_sparse = round(n_requested * config.sparse_fraction)
        n_dense = n_requested - n_sparse

        chosen = rng.sample(sparse, min(n_sparse, len(sparse)))
        chosen += rng.sample(dense, min(n_dense, len(dense)))

        remaining = [s for s in scene_ids if s not in chosen]
        rng.shuffle(remaining)
        while len(chosen) < n_requested and remaining:
            chosen.append(remaining.pop())

        result[split] = sorted(chosen[:n_requested])

    return result


def write_subset_yaml(subset: dict[str, list[str]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        yaml.safe_dump(subset, f, sort_keys=True)


def read_subset_yaml(path: Path) -> dict[str, list[str]]:
    with Path(path).open() as f:
        return yaml.safe_load(f)
