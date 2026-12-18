from pathlib import Path

import pandas as pd
import pytest

from marlin.data.labels import (
    assert_split_integrity,
    labels_for_scene,
    load_official_labels,
)

REQUIRED_ROW = {
    "detect_scene_row": 1,
    "detect_scene_column": 1,
    "detect_lat": 0.0,
    "detect_lon": 0.0,
}


def _write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def test_load_official_labels_tags_split_by_file(tmp_path: Path):
    _write_csv(tmp_path / "train.csv", [{"scene_id": "s1", **REQUIRED_ROW}])
    _write_csv(tmp_path / "validation.csv", [{"scene_id": "s2", **REQUIRED_ROW}])

    labels = load_official_labels(tmp_path)

    assert set(labels["split"]) == {"train", "validation"}
    assert labels.loc[labels["scene_id"] == "s1", "split"].iloc[0] == "train"
    assert labels.loc[labels["scene_id"] == "s2", "split"].iloc[0] == "validation"


def test_load_official_labels_raises_if_no_split_files(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_official_labels(tmp_path)


def test_load_official_labels_raises_on_missing_required_column(tmp_path: Path):
    _write_csv(tmp_path / "train.csv", [{"scene_id": "s1"}])
    with pytest.raises(ValueError, match="missing required columns"):
        load_official_labels(tmp_path)


def test_assert_split_integrity_rejects_scene_in_two_splits():
    labels = pd.DataFrame(
        {
            "scene_id": ["s1", "s1"],
            "split": ["train", "validation"],
        }
    )
    with pytest.raises(ValueError, match="more than one split"):
        assert_split_integrity(labels)


def test_assert_split_integrity_passes_when_clean():
    labels = pd.DataFrame(
        {
            "scene_id": ["s1", "s2"],
            "split": ["train", "validation"],
        }
    )
    assert_split_integrity(labels)  # must not raise


def test_labels_for_scene_filters_correctly(tmp_path: Path):
    _write_csv(
        tmp_path / "train.csv",
        [
            {"scene_id": "s1", **REQUIRED_ROW},
            {"scene_id": "s2", **REQUIRED_ROW},
        ],
    )
    labels = load_official_labels(tmp_path)

    subset = labels_for_scene(labels, "s1")
    assert len(subset) == 1
    assert subset.iloc[0]["scene_id"] == "s1"
