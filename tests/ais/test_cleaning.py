from datetime import UTC, datetime

import pandas as pd

from marlin.ais.cleaning import (
    clean_messages,
    drop_duplicate_messages,
    drop_invalid_positions,
    filter_speed_outliers,
    sort_by_mmsi_time,
)
from marlin.ais.synthetic import generate_synthetic_track

START = datetime(2024, 1, 1, tzinfo=UTC)


def test_drop_invalid_positions_removes_out_of_range_lat_lon():
    df = pd.DataFrame(
        [
            {"mmsi": "1", "timestamp": START, "lat": 91.0, "lon": 0.0},
            {"mmsi": "1", "timestamp": START, "lat": 10.0, "lon": 200.0},
            {"mmsi": "1", "timestamp": START, "lat": 10.0, "lon": 20.0},
        ]
    )
    result = drop_invalid_positions(df)
    assert len(result) == 1


def test_drop_duplicate_messages():
    df = pd.DataFrame(
        [
            {"mmsi": "1", "timestamp": START, "lat": 1.0, "lon": 1.0},
            {"mmsi": "1", "timestamp": START, "lat": 1.0, "lon": 1.0},
        ]
    )
    result = drop_duplicate_messages(df)
    assert len(result) == 1


def test_sort_by_mmsi_time():
    df = pd.DataFrame(
        [
            {"mmsi": "2", "timestamp": START, "lat": 0.0, "lon": 0.0},
            {"mmsi": "1", "timestamp": START, "lat": 0.0, "lon": 0.0},
        ]
    )
    result = sort_by_mmsi_time(df)
    assert list(result["mmsi"]) == ["1", "2"]


def test_filter_speed_outliers_removes_injected_jump():
    track = generate_synthetic_track(
        "123", START, n_points=10, interval_s=60.0, speed_mps=5.0, outlier_indices={5}
    )
    cleaned = filter_speed_outliers(track, max_speed_mps=25.0)

    assert len(cleaned) == 9
    outlier_time = track.iloc[5]["timestamp"]
    assert outlier_time not in set(cleaned["timestamp"])


def test_filter_speed_outliers_does_not_cascade_reject_after_outlier():
    # the point *after* the outlier should still be judged against the last
    # good point, not against the outlier itself
    track = generate_synthetic_track(
        "123", START, n_points=10, interval_s=60.0, speed_mps=5.0, outlier_indices={5}
    )
    cleaned = filter_speed_outliers(track, max_speed_mps=25.0)

    kept_times = set(cleaned["timestamp"])
    for i in [4, 6, 7, 8, 9]:
        assert track.iloc[i]["timestamp"] in kept_times


def test_filter_speed_outliers_keeps_clean_track_intact():
    track = generate_synthetic_track("123", START, n_points=10, interval_s=60.0, speed_mps=5.0)
    cleaned = filter_speed_outliers(track, max_speed_mps=25.0)
    assert len(cleaned) == len(track)


def test_clean_messages_full_pipeline():
    track = generate_synthetic_track(
        "123", START, n_points=10, interval_s=60.0, speed_mps=5.0, outlier_indices={3}
    )
    # inject a duplicate and an invalid row too
    dup = track.iloc[[0]].copy()
    invalid = pd.DataFrame([{"mmsi": "123", "timestamp": START, "lat": 999.0, "lon": 0.0}])
    dirty = pd.concat([track, dup, invalid], ignore_index=True)

    cleaned = clean_messages(dirty)

    assert len(cleaned) == 9  # 10 points - 1 outlier (dup and invalid both dropped)
    assert cleaned["lat"].between(-90, 90).all()
