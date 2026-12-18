from pathlib import Path

import pandas as pd
import pytest

from marlin.data.density import compute_scene_density, tag_density, write_scene_stats


def _labels(n_vessel_true: int, n_other: int = 0) -> pd.DataFrame:
    rows = [{"is_vessel": True} for _ in range(n_vessel_true)]
    rows += [{"is_vessel": None} for _ in range(n_other)]
    return pd.DataFrame(rows)


def test_compute_scene_density_basic():
    labels = _labels(n_vessel_true=10)
    # 1000px x 1000px @ 10m/px -> 10km x 10km -> 100 km^2
    density = compute_scene_density(
        "s1", "train", labels, width_px=1000, height_px=1000, pixel_size_m=10.0
    )

    assert density.area_km2 == pytest.approx(100.0)
    assert density.n_vessels == 10
    assert density.vessels_per_1000_km2 == pytest.approx(100.0)


def test_compute_scene_density_ignores_ambiguous_is_vessel():
    labels = _labels(n_vessel_true=3, n_other=5)
    density = compute_scene_density(
        "s1", "train", labels, width_px=1000, height_px=1000, pixel_size_m=10.0
    )
    assert density.n_vessels == 3  # ambiguous (NaN) detections never counted


def test_compute_scene_density_rejects_zero_area():
    with pytest.raises(ValueError):
        compute_scene_density(
            "s1", "train", _labels(0), width_px=0, height_px=100, pixel_size_m=10.0
        )


def test_tag_density_splits_around_median():
    labels_sparse = _labels(1)
    labels_dense = _labels(100)
    d_sparse = compute_scene_density("sparse", "train", labels_sparse, 1000, 1000, 10.0)
    d_dense = compute_scene_density("dense", "train", labels_dense, 1000, 1000, 10.0)

    tagged = tag_density([d_sparse, d_dense])
    tags = {d.scene_id: d.density_tag for d in tagged}

    assert tags["sparse"] == "sparse"
    assert tags["dense"] == "dense"


def test_tag_density_empty_list():
    assert tag_density([]) == []


def test_write_scene_stats_csv(tmp_path: Path):
    density = compute_scene_density("s1", "train", _labels(5), 1000, 1000, 10.0)
    path = tmp_path / "outputs" / "data" / "scene_stats.csv"

    write_scene_stats([density], path)

    df = pd.read_csv(path)
    assert len(df) == 1
    assert df.iloc[0]["scene_id"] == "s1"
    assert df.iloc[0]["n_vessels"] == 5
