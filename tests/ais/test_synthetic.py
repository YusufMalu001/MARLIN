from datetime import UTC, datetime

import pytest

from marlin.ais.geo import haversine_distance_m
from marlin.ais.synthetic import generate_synthetic_track

START = datetime(2024, 1, 1, tzinfo=UTC)


def test_generates_requested_number_of_points():
    track = generate_synthetic_track("123", START, n_points=10)
    assert len(track) == 10


def test_points_move_at_the_configured_speed():
    track = generate_synthetic_track(
        "123", START, n_points=5, interval_s=60.0, speed_mps=10.0, position_noise_m=0.0
    )
    for i in range(1, len(track)):
        a, b = track.iloc[i - 1], track.iloc[i]
        distance = haversine_distance_m(a["lat"], a["lon"], b["lat"], b["lon"])
        assert distance == pytest.approx(600.0, rel=0.01)  # 10 m/s * 60s


def test_drop_indices_removes_those_points():
    track = generate_synthetic_track("123", START, n_points=10, drop_indices={2, 5})
    assert len(track) == 8


def test_outlier_indices_displace_the_point():
    track_plain = generate_synthetic_track("123", START, n_points=5, outlier_indices=set())
    track_outlier = generate_synthetic_track("123", START, n_points=5, outlier_indices={2})

    plain_point = track_plain.iloc[2]
    outlier_point = track_outlier.iloc[2]
    distance = haversine_distance_m(
        plain_point["lat"], plain_point["lon"], outlier_point["lat"], outlier_point["lon"]
    )
    assert distance > 10_000.0


def test_is_seed_deterministic_with_noise():
    track_a = generate_synthetic_track("123", START, n_points=10, position_noise_m=5.0, seed=7)
    track_b = generate_synthetic_track("123", START, n_points=10, position_noise_m=5.0, seed=7)
    assert track_a["lat"].equals(track_b["lat"])
    assert track_a["lon"].equals(track_b["lon"])
