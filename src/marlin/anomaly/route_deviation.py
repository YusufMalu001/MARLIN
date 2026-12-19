"""Category 3: route deviation.

Combines two documented signals, per-track:
- mean dead-reckoning (constant-velocity) prediction error, in metres -
  primary, interpretable: a track that keeps surprising a simple motion
  model is behaving unpredictably relative to its own recent motion.
- DBSCAN clustering of all tracks' positions, pooled, in a local metric
  projection - a point DBSCAN calls noise (no "typical route" neighborhood)
  counts as off-route. Satisfies the task's explicit request to use DBSCAN
  trajectory clustering as one of the three named detector families.

The two signals are blended by a fixed, documented weighted average - not a
learned combination.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from marlin.ais.geo import haversine_distance_m
from marlin.anomaly.schemas import AnomalyRecord, AnomalyType, RouteDeviationConfig
from marlin.anomaly.trajectory_features import dead_reckoning_errors_m


def _local_xy(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    """Flat-earth local projection, metres, good enough at scene scale -
    same small-distance approximation `marlin.ais.geo` itself documents."""
    north_m = haversine_distance_m(ref_lat, ref_lon, lat, ref_lon)
    north_m *= 1.0 if lat >= ref_lat else -1.0
    east_m = haversine_distance_m(ref_lat, ref_lon, ref_lat, lon)
    east_m *= 1.0 if lon >= ref_lon else -1.0
    return north_m, east_m


def _dbscan_noise_fraction_by_track(
    tracks: dict[str, pd.DataFrame], config: RouteDeviationConfig
) -> dict[str, float]:
    all_lats = [lat for track in tracks.values() for lat in track["lat"]]
    all_lons = [lon for track in tracks.values() for lon in track["lon"]]
    if not all_lats:
        return {}
    ref_lat, ref_lon = float(np.mean(all_lats)), float(np.mean(all_lons))

    track_id_per_point = []
    xy_points = []
    for track_id, track in tracks.items():
        for lat, lon in zip(track["lat"], track["lon"], strict=True):
            xy_points.append(_local_xy(lat, lon, ref_lat, ref_lon))
            track_id_per_point.append(track_id)

    labels = DBSCAN(eps=config.dbscan_eps_m, min_samples=config.dbscan_min_samples).fit_predict(
        np.array(xy_points)
    )

    noise_counts: dict[str, int] = {}
    total_counts: dict[str, int] = {}
    for track_id, label in zip(track_id_per_point, labels, strict=True):
        total_counts[track_id] = total_counts.get(track_id, 0) + 1
        if label == -1:
            noise_counts[track_id] = noise_counts.get(track_id, 0) + 1
    return {
        track_id: noise_counts.get(track_id, 0) / total_counts[track_id]
        for track_id in tracks
    }


def score_route_deviation(
    tracks: dict[str, pd.DataFrame],
    scene_id: str,
    config: RouteDeviationConfig | None = None,
) -> list[AnomalyRecord]:
    config = config or RouteDeviationConfig()
    noise_fraction_by_track = _dbscan_noise_fraction_by_track(tracks, config)

    output = []
    for track_id, track in tracks.items():
        dr_errors = dead_reckoning_errors_m(track)
        mean_dr_error = float(dr_errors.mean()) if dr_errors.size else 0.0
        dr_term = float(np.clip(mean_dr_error / config.dead_reckoning_error_scale_m, 0.0, 1.0))
        noise_fraction = noise_fraction_by_track.get(track_id, 0.0)

        score = config.w_dead_reckoning * dr_term + config.w_dbscan_noise * noise_fraction
        last = track.iloc[-1]
        output.append(
            AnomalyRecord(
                anomaly_type=AnomalyType.ROUTE_DEVIATION,
                scene_id=scene_id,
                track_id=track_id,
                time=last["timestamp"],
                lon=float(last["lon"]),
                lat=float(last["lat"]),
                score=float(np.clip(score, 0.0, 1.0)),
                confidence=1.0,
                review_recommended=score >= config.review_threshold,
                evidence=[
                    f"mean dead-reckoning prediction error {mean_dr_error:.0f}m",
                    f"fraction of fixes off the typical-route DBSCAN cluster "
                    f"{noise_fraction:.2f}",
                ],
                contributing_features={
                    "mean_dead_reckoning_error_m": mean_dr_error,
                    "dbscan_noise_fraction": noise_fraction,
                },
            )
        )
    return output
