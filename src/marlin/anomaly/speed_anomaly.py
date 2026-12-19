"""Category 4: speed anomaly.

Primary: a robust MAD-based z-score of a track's mean speed against its
`VesselClass` peers' pooled speed distribution - interpretable-first, per
the task's own framing. Secondary cross-check: `LocalOutlierFactor` over
`[speed_mean, speed_std]` within the same class group, satisfying the task's
named LOF detector requirement. No `VesselClass` is available from
`build_tracks()` alone; callers supply it, same as `marlin.anomaly.loitering`
- a track missing from the mapping is grouped under `VesselClass.UNKNOWN`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

from marlin.anomaly.schemas import AnomalyRecord, AnomalyType, SpeedAnomalyConfig
from marlin.anomaly.trajectory_features import speed_series_mps
from marlin.data.observations import VesselClass


def _speed_stats(track: pd.DataFrame) -> tuple[float, float]:
    speeds = speed_series_mps(track)
    if speeds.size == 0:
        return 0.0, 0.0
    return float(speeds.mean()), float(speeds.std())


def _mad_zscores(values: np.ndarray, config: SpeedAnomalyConfig) -> np.ndarray:
    median = np.median(values)
    deviations = np.abs(values - median)
    mad = np.median(deviations)
    if mad == 0:
        # More than half the values sit exactly at the median (a tied
        # majority), so MAD collapses to 0 even though minority outliers
        # exist - fall back to the mean absolute deviation instead, the
        # standard remedy for this degenerate case.
        mad = deviations.mean()
    if mad == 0:
        return np.zeros_like(values)
    return (values - median) / (config.mad_consistency_constant * mad)


def _lof_scores(features: np.ndarray, config: SpeedAnomalyConfig) -> np.ndarray:
    if len(features) < config.min_tracks_for_lof:
        return np.zeros(len(features))
    lof = LocalOutlierFactor(n_neighbors=config.lof_n_neighbors)
    lof.fit_predict(features)
    # negative_outlier_factor_: close to -1 is normal, more negative = more
    # anomalous. Flip sign and clip to [0,1]-ish via a scaled sigmoid.
    raw = -lof.negative_outlier_factor_ - 1.0
    return 1.0 / (1.0 + np.exp(-4.0 * raw))


def score_speed_anomaly(
    tracks: dict[str, pd.DataFrame],
    scene_id: str,
    vessel_class_by_track: dict[str, VesselClass] | None = None,
    config: SpeedAnomalyConfig | None = None,
) -> list[AnomalyRecord]:
    config = config or SpeedAnomalyConfig()
    vessel_class_by_track = vessel_class_by_track or {}

    groups: dict[VesselClass, list[str]] = {}
    for track_id in tracks:
        vessel_class = vessel_class_by_track.get(track_id, VesselClass.UNKNOWN)
        groups.setdefault(vessel_class, []).append(track_id)

    output = []
    for track_ids in groups.values():
        stats = {track_id: _speed_stats(tracks[track_id]) for track_id in track_ids}
        means = np.array([stats[t][0] for t in track_ids])
        zscores = np.abs(_mad_zscores(means, config))
        zscore_terms = np.clip(zscores / config.zscore_scale, 0.0, 1.0)

        features = np.array([stats[t] for t in track_ids])
        lof_terms = _lof_scores(features, config)

        for i, track_id in enumerate(track_ids):
            score = float(
                np.clip(
                    config.w_zscore * zscore_terms[i] + config.w_lof * lof_terms[i], 0.0, 1.0
                )
            )
            mean_speed, std_speed = stats[track_id]
            last = tracks[track_id].iloc[-1]
            output.append(
                AnomalyRecord(
                    anomaly_type=AnomalyType.SPEED_ANOMALY,
                    scene_id=scene_id,
                    track_id=track_id,
                    time=last["timestamp"],
                    lon=float(last["lon"]),
                    lat=float(last["lat"]),
                    score=score,
                    confidence=1.0,
                    review_recommended=score >= config.review_threshold,
                    evidence=[
                        f"mean speed {mean_speed:.2f} m/s, "
                        f"robust z-score {zscores[i]:.2f} vs class peers",
                        f"LOF cross-check contribution {lof_terms[i]:.2f}",
                    ],
                    contributing_features={
                        "mean_speed_mps": mean_speed,
                        "speed_std_mps": std_speed,
                        "mad_zscore": float(zscores[i]),
                        "lof_term": float(lof_terms[i]),
                    },
                )
            )
    return output
