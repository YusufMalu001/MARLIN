"""End-to-end check: synthetic messages (with a dropped point, a duplicate,
and an outlier) -> cleaning -> track building -> interpolation at a query
time inside a gap, tying marlin.ais together."""

from datetime import UTC, datetime, timedelta

import pandas as pd

from marlin.ais.cleaning import clean_messages
from marlin.ais.interpolate import interpolate_position
from marlin.ais.schemas import InterpolationMethod
from marlin.ais.synthetic import generate_synthetic_track
from marlin.ais.tracks import build_tracks, track_time_range

START = datetime(2024, 1, 1, tzinfo=UTC)


def test_full_ais_pipeline(tmp_path):
    track_a = generate_synthetic_track(
        "111111111",
        START,
        n_points=20,
        interval_s=60.0,
        speed_mps=6.0,
        heading_deg=30.0,
        drop_indices={10},
        outlier_indices={5},
        seed=1,
    )
    track_b = generate_synthetic_track(
        "222222222", START, n_points=5, interval_s=60.0, speed_mps=3.0, heading_deg=200.0, seed=2
    )

    duplicate_row = track_a.iloc[[0]].copy()
    invalid_row = pd.DataFrame(
        [{"mmsi": "111111111", "timestamp": START, "lat": 999.0, "lon": 0.0, "source": "synthetic"}]
    )
    raw = pd.concat([track_a, track_b, duplicate_row, invalid_row], ignore_index=True)

    cleaned = clean_messages(raw)

    # the outlier, duplicate, and invalid rows must be gone; the dropped
    # point (10) was never in track_a to begin with
    assert len(cleaned) == len(track_a) - 1 + len(track_b)  # -1 for the outlier only

    tracks = build_tracks(cleaned)
    assert set(tracks.keys()) == {"111111111", "222222222"}

    track_1 = tracks["111111111"]
    start, end = track_time_range(track_1)
    assert start == track_1["timestamp"].iloc[0]
    assert end == track_1["timestamp"].iloc[-1]

    # query inside the gap left by drop_indices={10} (between points 9 and 11)
    gap_query_time = pd.Timestamp(START) + timedelta(seconds=10 * 60 + 30)
    result = interpolate_position(track_1, gap_query_time)

    assert result.method == InterpolationMethod.LINEAR
    assert result.uncertainty_m > 0.0  # never presented as exact/ground truth

    # query well before the track start: extrapolation, not interpolation
    before_result = interpolate_position(track_1, pd.Timestamp(START) - timedelta(hours=1))
    assert before_result.method == InterpolationMethod.EXTRAPOLATION
    assert before_result.uncertainty_m > result.uncertainty_m
