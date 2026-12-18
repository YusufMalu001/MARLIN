"""Label loading and official split handling.

The official xView3 split is preserved exactly as published: per split label
files (train.csv / validation.csv / test.csv — see
scripts/download_xview3_subset.md), never a split we construct ourselves.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from marlin.data.schemas import LABEL_REQUIRED_COLUMNS, Split

SPLIT_FILENAMES: dict[Split, str] = {
    "train": "train.csv",
    "validation": "validation.csv",
    "test": "test.csv",
}


def load_labels_csv(path: Path) -> pd.DataFrame:
    """Reads one labels CSV and checks it has the columns this project relies on."""
    df = pd.read_csv(path)
    missing = set(LABEL_REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: labels CSV missing required columns: {sorted(missing)}")
    return df


def load_official_labels(labels_root: Path) -> pd.DataFrame:
    """Loads every official split file present under `labels_root` and tags each
    row with its `split`, taken from which file it came from — never inferred or
    re-derived. Raises if no split files are found, or if a scene_id appears
    under more than one split (a corrupted or hand-edited label set)."""
    labels_root = Path(labels_root)
    frames = []
    for split, filename in SPLIT_FILENAMES.items():
        path = labels_root / filename
        if not path.exists():
            continue
        df = load_labels_csv(path)
        df = df.copy()
        df["split"] = split
        frames.append(df)

    if not frames:
        raise FileNotFoundError(
            f"no official split label files ({list(SPLIT_FILENAMES.values())}) found "
            f"under {labels_root}"
        )

    combined = pd.concat(frames, ignore_index=True)
    assert_split_integrity(combined)
    return combined


def assert_split_integrity(labels: pd.DataFrame) -> None:
    """Raises if any scene_id is assigned to more than one split."""
    split_counts = labels.groupby("scene_id")["split"].nunique()
    offending = sorted(split_counts[split_counts > 1].index)
    if offending:
        raise ValueError(f"scene(s) appear in more than one split: {offending}")


def labels_for_scene(labels: pd.DataFrame, scene_id: str) -> pd.DataFrame:
    return labels.loc[labels["scene_id"] == scene_id].reset_index(drop=True)
