"""Groups cleaned AIS messages into one track (time-sorted DataFrame) per
mmsi."""

from __future__ import annotations

import pandas as pd


def build_tracks(messages: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Splits a cleaned message table into one time-sorted DataFrame per
    mmsi. Callers should run `marlin.ais.cleaning.clean_messages` first —
    this does no cleaning of its own."""
    tracks = {}
    for mmsi, group in messages.groupby("mmsi", sort=False):
        tracks[mmsi] = group.sort_values("timestamp").reset_index(drop=True)
    return tracks


def track_time_range(track: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    if track.empty:
        raise ValueError("track is empty")
    return track["timestamp"].iloc[0], track["timestamp"].iloc[-1]
