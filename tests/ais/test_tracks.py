from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from marlin.ais.tracks import build_tracks, track_time_range

START = datetime(2024, 1, 1, tzinfo=UTC)


def test_build_tracks_splits_by_mmsi():
    df = pd.DataFrame(
        [
            {"mmsi": "1", "timestamp": START, "lat": 0.0, "lon": 0.0},
            {"mmsi": "2", "timestamp": START, "lat": 1.0, "lon": 1.0},
            {"mmsi": "1", "timestamp": START, "lat": 2.0, "lon": 2.0},
        ]
    )
    tracks = build_tracks(df)
    assert set(tracks.keys()) == {"1", "2"}
    assert len(tracks["1"]) == 2
    assert len(tracks["2"]) == 1


def test_build_tracks_sorts_each_track_by_time():
    df = pd.DataFrame(
        [
            {"mmsi": "1", "timestamp": START + timedelta(seconds=60), "lat": 0.0, "lon": 0.0},
            {"mmsi": "1", "timestamp": START, "lat": 1.0, "lon": 1.0},
        ]
    )
    tracks = build_tracks(df)
    assert list(tracks["1"]["timestamp"]) == sorted(tracks["1"]["timestamp"])


def test_track_time_range():
    df = pd.DataFrame(
        [
            {"timestamp": START, "lat": 0.0, "lon": 0.0},
            {"timestamp": START + timedelta(seconds=120), "lat": 1.0, "lon": 1.0},
        ]
    )
    start, end = track_time_range(df)
    assert start == START
    assert end == START + timedelta(seconds=120)


def test_track_time_range_raises_on_empty():
    with pytest.raises(ValueError, match="empty"):
        track_time_range(pd.DataFrame(columns=["timestamp"]))
