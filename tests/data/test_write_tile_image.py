import numpy as np
from PIL import Image

from marlin.data.yolo import write_tile_image


def test_writes_readable_three_channel_png(tmp_path):
    vv = np.full((50, 60), -10.0)
    vh = np.full((50, 60), -15.0)
    tile_stem = tmp_path / "images" / "train" / "scene_a_r0_c0"

    png_path = write_tile_image(vv, vh, tile_stem)

    assert png_path.exists()
    assert png_path.suffix == ".png"
    with Image.open(png_path) as img:
        assert img.mode == "RGB"
        assert img.size == (60, 50)


def test_creates_parent_directories(tmp_path):
    vv = np.zeros((10, 10))
    vh = np.zeros((10, 10))
    tile_stem = tmp_path / "nested" / "dir" / "tile"

    png_path = write_tile_image(vv, vh, tile_stem)

    assert png_path.parent.is_dir()
