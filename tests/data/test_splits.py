from pathlib import Path

import pandas as pd

from marlin.data.schemas import SubsetConfig
from marlin.data.splits import read_subset_yaml, select_subset, write_subset_yaml


def _synthetic_labels(n_train: int = 20, n_val: int = 10, n_test: int = 10) -> pd.DataFrame:
    rows = []
    for split, n in [("train", n_train), ("validation", n_val), ("test", n_test)]:
        for i in range(n):
            # vary detection counts per scene: more rows for higher i
            n_detections = 1 + (i % 5)
            for _ in range(n_detections):
                rows.append({"scene_id": f"{split}_scene_{i}", "split": split})
    return pd.DataFrame(rows)


def test_select_subset_respects_official_split_membership():
    labels = _synthetic_labels()
    config = SubsetConfig(seed=0, n_train=8, n_val=3, n_test=3)

    subset = select_subset(labels, config)

    train_scene_ids = set(labels.loc[labels["split"] == "train", "scene_id"])
    assert set(subset["train"]).issubset(train_scene_ids)
    assert len(subset["train"]) == 8
    assert len(subset["validation"]) == 3
    assert len(subset["test"]) == 3


def test_select_subset_is_deterministic():
    labels = _synthetic_labels()
    config = SubsetConfig(seed=42)

    first = select_subset(labels, config)
    second = select_subset(labels, config)

    assert first == second


def test_select_subset_different_seeds_can_differ():
    labels = _synthetic_labels()
    first = select_subset(labels, SubsetConfig(seed=1))
    second = select_subset(labels, SubsetConfig(seed=2))

    assert first != second


def test_select_subset_keeps_all_scenes_when_split_smaller_than_request():
    labels = _synthetic_labels(n_train=3, n_val=2, n_test=1)
    config = SubsetConfig(seed=0, n_train=8, n_val=3, n_test=3)

    subset = select_subset(labels, config)

    assert len(subset["train"]) == 3
    assert len(subset["test"]) == 1


def test_subset_yaml_round_trip(tmp_path: Path):
    subset = {"train": ["a", "b"], "validation": ["c"], "test": ["d"]}
    path = tmp_path / "configs" / "subset.yaml"

    write_subset_yaml(subset, path)
    loaded = read_subset_yaml(path)

    assert loaded == subset
