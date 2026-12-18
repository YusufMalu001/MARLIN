"""AIS message cleaning: invalid positions, duplicates, and speed outliers
(a broadcast whose implied speed from the last *kept* point is physically
implausible — usually a bad GPS fix)."""

from __future__ import annotations

import pandas as pd

from marlin.ais.geo import haversine_distance_m

DEFAULT_MAX_SPEED_MPS = 25.0  # ~49 knots; generous for most commercial vessels


def drop_invalid_positions(df: pd.DataFrame) -> pd.DataFrame:
    valid = (
        df["lat"].between(-90, 90)
        & df["lon"].between(-180, 180)
        & df["timestamp"].notna()
        & df["mmsi"].notna()
    )
    return df.loc[valid].reset_index(drop=True)


def drop_duplicate_messages(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(subset=["mmsi", "timestamp"]).reset_index(drop=True)


def sort_by_mmsi_time(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True)


def filter_speed_outliers(
    df: pd.DataFrame, max_speed_mps: float = DEFAULT_MAX_SPEED_MPS
) -> pd.DataFrame:
    """Drops a message if its implied speed from the last *kept* message of
    the same mmsi exceeds `max_speed_mps` — comparing against the last kept
    point (not simply the previous row) means one bad fix doesn't cause every
    point after it to also look like an outlier."""
    kept_groups = []
    for _, group in df.groupby("mmsi", sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        keep_mask = [True] * len(group)
        last_kept_idx = 0

        for i in range(1, len(group)):
            prev = group.iloc[last_kept_idx]
            curr = group.iloc[i]
            dt = (curr["timestamp"] - prev["timestamp"]).total_seconds()
            if dt <= 0:
                keep_mask[i] = False
                continue

            distance = haversine_distance_m(prev["lat"], prev["lon"], curr["lat"], curr["lon"])
            if distance / dt > max_speed_mps:
                keep_mask[i] = False
            else:
                last_kept_idx = i

        kept_groups.append(group.loc[keep_mask])

    if not kept_groups:
        return df.iloc[0:0]
    return pd.concat(kept_groups, ignore_index=True)


def clean_messages(
    df: pd.DataFrame, max_speed_mps: float = DEFAULT_MAX_SPEED_MPS
) -> pd.DataFrame:
    """The full cleaning pipeline, in order: drop invalid positions, drop
    duplicate (mmsi, timestamp) rows, sort, then drop speed outliers."""
    df = drop_invalid_positions(df)
    df = drop_duplicate_messages(df)
    df = sort_by_mmsi_time(df)
    return filter_speed_outliers(df, max_speed_mps)
