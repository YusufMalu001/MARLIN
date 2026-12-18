from pathlib import Path

import rasterio

from marlin.data.schemas import CHANNEL_FILES, LABEL_REQUIRED_COLUMNS
from marlin.data.synthetic import generate_synthetic_scene


def test_generate_synthetic_scene_writes_all_channels(tmp_path: Path):
    generate_synthetic_scene(tmp_path, "scene_a", height=32, width=48, n_vessels=4, seed=0)

    scene_dir = tmp_path / "scene_a"
    generated_channels = ("VV", "VH", "bathymetry", "wind_speed", "wind_direction", "owi_mask")
    for name in generated_channels:
        path = scene_dir / CHANNEL_FILES[name]
        assert path.exists()
        with rasterio.open(path) as ds:
            assert ds.height == 32
            assert ds.width == 48
            assert ds.crs is not None


def test_generate_synthetic_scene_labels_schema(tmp_path: Path):
    labels = generate_synthetic_scene(tmp_path, "scene_b", height=32, width=32, n_vessels=6, seed=0)

    assert len(labels) == 6
    for col in LABEL_REQUIRED_COLUMNS:
        assert col in labels.columns
    assert labels["detect_scene_row"].between(0, 31).all()
    assert labels["detect_scene_column"].between(0, 31).all()
    assert labels["detect_lat"].between(-90, 90).all()
    assert labels["detect_lon"].between(-180, 180).all()


def test_generate_synthetic_scene_is_seed_deterministic(tmp_path: Path):
    labels_a = generate_synthetic_scene(tmp_path / "a", "scene_c", seed=7, n_vessels=5)
    labels_b = generate_synthetic_scene(tmp_path / "b", "scene_c", seed=7, n_vessels=5)

    pd_cols = ["detect_scene_row", "detect_scene_column", "detect_lat", "detect_lon"]
    assert labels_a[pd_cols].equals(labels_b[pd_cols])
