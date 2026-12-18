import numpy as np

from marlin.data.channels import sar_to_three_channel_uint8


def test_output_shape_and_dtype() -> None:
    vv = np.full((4, 5), -10.0)
    vh = np.full((4, 5), -15.0)

    image = sar_to_three_channel_uint8(vv, vh)

    assert image.shape == (4, 5, 3)
    assert image.dtype == np.uint8


def test_mismatched_shapes_rejected() -> None:
    vv = np.zeros((4, 5))
    vh = np.zeros((4, 6))

    try:
        sar_to_three_channel_uint8(vv, vh)
    except ValueError:
        return
    raise AssertionError("expected ValueError for mismatched shapes")


def test_invalid_vh_zeros_vh_and_ratio_channels() -> None:
    vv = np.full((2, 2), -5.0)
    vh = np.full((2, 2), np.nan)

    image = sar_to_three_channel_uint8(vv, vh)

    assert np.all(image[..., 1] == 0)
    assert np.all(image[..., 2] == 0)
    assert np.all(image[..., 0] > 0)


def test_brighter_vv_gives_higher_vv_channel_value() -> None:
    bright_vv = np.full((2, 2), 0.0)
    dim_vv = np.full((2, 2), -30.0)
    vh = np.full((2, 2), -15.0)

    bright_image = sar_to_three_channel_uint8(bright_vv, vh)
    dim_image = sar_to_three_channel_uint8(dim_vv, vh)

    assert bright_image[0, 0, 0] > dim_image[0, 0, 0]


def test_ratio_channel_responds_to_vv_vh_difference() -> None:
    vh = np.full((2, 2), -20.0)
    small_gap_vv = np.full((2, 2), -19.0)
    large_gap_vv = np.full((2, 2), -5.0)

    small_gap_image = sar_to_three_channel_uint8(small_gap_vv, vh)
    large_gap_image = sar_to_three_channel_uint8(large_gap_vv, vh)

    assert large_gap_image[0, 0, 2] > small_gap_image[0, 0, 2]
