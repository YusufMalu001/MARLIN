"""Category 2: unusual loitering.

Features `[dwell_time_s, low_speed_fraction, mean_speed_mps]` per track,
scored by `IsolationForest` fit per `VesselClass` group - a vessel is
compared against its own class's behavior, not a global pool, since dwell
time that is routine for a small fishing vessel can be highly unusual for a
cargo ship. No `VesselClass` is available from `build_tracks()` alone (plain
AIS messages carry no type code), so callers supply it explicitly from
wherever they already compute it (e.g. `AisObservation.vessel_class`); a
track missing from that mapping is grouped under `VesselClass.UNKNOWN`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from marlin.anomaly.schemas import AnomalyRecord, AnomalyType, LoiteringConfig
from marlin.anomaly.trajectory_features import (
    dwell_time_s_within_radius,
    low_speed_fraction,
    speed_series_mps,
)
from marlin.data.observations import VesselClass


def _track_features(track: pd.DataFrame, config: LoiteringConfig) -> np.ndarray:
    dwell_s = dwell_time_s_within_radius(track, config.dwell_radius_m)
    low_speed = low_speed_fraction(track, config.low_speed_threshold_mps)
    speeds = speed_series_mps(track)
    mean_speed = float(speeds.mean()) if speeds.size else 0.0
    return np.array([dwell_s, low_speed, mean_speed])


def _scores_for_group(
    track_ids: list[str], features: np.ndarray, config: LoiteringConfig
) -> dict[str, float]:
    if len(track_ids) < config.min_tracks_for_isolation_forest:
        # Data-sparsity fallback: too few tracks in this class to trust an
        # IsolationForest fit - use a z-score on dwell_time alone instead.
        dwell = features[:, 0]
        std = dwell.std()
        if std == 0:
            return dict.fromkeys(track_ids, 0.0)
        z = (dwell - dwell.mean()) / std
        normalized = np.clip(z / config.fallback_zscore_threshold, 0.0, 1.0)
        return dict(zip(track_ids, normalized.tolist(), strict=True))

    model = IsolationForest(
        n_estimators=config.isolation_forest_n_estimators,
        contamination=config.isolation_forest_contamination,
        random_state=config.random_state,
    )
    model.fit(features)
    # decision_function: higher = more normal. Flip and normalize to [0,1]
    # via a sigmoid so very normal points don't go negative.
    raw = -model.decision_function(features)
    normalized = 1.0 / (1.0 + np.exp(-4.0 * raw))
    return dict(zip(track_ids, normalized.tolist(), strict=True))


def score_loitering(
    tracks: dict[str, pd.DataFrame],
    scene_id: str,
    vessel_class_by_track: dict[str, VesselClass] | None = None,
    config: LoiteringConfig | None = None,
) -> list[AnomalyRecord]:
    config = config or LoiteringConfig()
    vessel_class_by_track = vessel_class_by_track or {}

    groups: dict[VesselClass, list[str]] = {}
    for track_id in tracks:
        vessel_class = vessel_class_by_track.get(track_id, VesselClass.UNKNOWN)
        groups.setdefault(vessel_class, []).append(track_id)

    scores: dict[str, float] = {}
    features_by_track: dict[str, np.ndarray] = {}
    for track_ids in groups.values():
        feature_rows = np.array(
            [_track_features(tracks[track_id], config) for track_id in track_ids]
        )
        for track_id, row in zip(track_ids, feature_rows, strict=True):
            features_by_track[track_id] = row
        scores.update(_scores_for_group(track_ids, feature_rows, config))

    output = []
    for track_id, track in tracks.items():
        score = scores[track_id]
        dwell_s, low_speed, mean_speed = features_by_track[track_id]
        last = track.iloc[-1]
        output.append(
            AnomalyRecord(
                anomaly_type=AnomalyType.LOITERING,
                scene_id=scene_id,
                track_id=track_id,
                time=last["timestamp"],
                lon=float(last["lon"]),
                lat=float(last["lat"]),
                score=score,
                confidence=1.0,
                review_recommended=score >= config.review_threshold,
                evidence=[
                    f"dwell time {dwell_s:.0f}s within {config.dwell_radius_m:.0f}m radius",
                    f"low-speed fraction {low_speed:.2f} "
                    f"(threshold {config.low_speed_threshold_mps:.1f} m/s)",
                    f"mean speed {mean_speed:.2f} m/s",
                ],
                contributing_features={
                    "dwell_time_s": float(dwell_s),
                    "low_speed_fraction": float(low_speed),
                    "mean_speed_mps": float(mean_speed),
                },
            )
        )
    return output
