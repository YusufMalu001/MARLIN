"""Synthetic anomaly injection and evaluation.

Real anomaly labels don't exist for this project (same gap as real-AIS
validation elsewhere in MARLIN), so evaluation injects labeled synthetic
anomalies into simulated AIS tracks and measures whether each category's
detector recovers the injected events - this measures "does the detector
recover what the simulator planted," not real-world anomaly detection
performance. Every function here says so in its own docstring too.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from marlin.anomaly.schemas import AnomalyRecord, AnomalyType, UnmatchedScoringConfig
from marlin.anomaly.unmatched_scoring import _environmental_reliability
from marlin.data.observations import SarObservation
from marlin.fusion.schemas import UnmatchedDetectionRecord


@dataclass
class InjectionConfig:
    """Hyperparameters for synthetic anomaly injection - documented, not
    tuned to make any one detector look good."""

    injection_fraction: float = 0.3  # fraction of tracks perturbed, per category
    loiter_window_points: int = 8
    loiter_jitter_radius_m: float = 50.0
    deviate_window_points: int = 5
    deviate_max_offset_m: float = 3000.0
    speed_spike_window_points: int = 3
    speed_spike_multiplier: float = 8.0
    gap_window_points: int = 4
    gap_extra_s: float = 7200.0
    seed: int = 0


@dataclass
class InjectedEvent:
    track_id: str
    anomaly_type: AnomalyType
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp


def _offset_point(
    lat: float, lon: float, north_m: float, east_m: float
) -> tuple[float, float]:
    from marlin.ais.geo import offset_latlon

    return offset_latlon(lat, lon, north_m, east_m)


def _inject_loiter(
    track: pd.DataFrame, config: InjectionConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, tuple[pd.Timestamp, pd.Timestamp]]:
    n = min(config.loiter_window_points, len(track))
    start = rng.integers(0, max(1, len(track) - n + 1))
    track = track.copy()
    center_lat, center_lon = track["lat"].iloc[start], track["lon"].iloc[start]
    for i in range(start, start + n):
        jitter_north = rng.uniform(-config.loiter_jitter_radius_m, config.loiter_jitter_radius_m)
        jitter_east = rng.uniform(-config.loiter_jitter_radius_m, config.loiter_jitter_radius_m)
        new_lat, new_lon = _offset_point(center_lat, center_lon, jitter_north, jitter_east)
        track.iloc[i, track.columns.get_loc("lat")] = new_lat
        track.iloc[i, track.columns.get_loc("lon")] = new_lon
    return track, (track["timestamp"].iloc[start], track["timestamp"].iloc[start + n - 1])


def _inject_deviate(
    track: pd.DataFrame, config: InjectionConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, tuple[pd.Timestamp, pd.Timestamp]]:
    n = min(config.deviate_window_points, len(track))
    start = rng.integers(0, max(1, len(track) - n + 1))
    track = track.copy()
    direction_deg = rng.uniform(0, 360)
    for j, i in enumerate(range(start, start + n)):
        offset_m = config.deviate_max_offset_m * (j + 1) / n
        north_m = offset_m * np.cos(np.radians(direction_deg))
        east_m = offset_m * np.sin(np.radians(direction_deg))
        new_lat, new_lon = _offset_point(
            track["lat"].iloc[i], track["lon"].iloc[i], north_m, east_m
        )
        track.iloc[i, track.columns.get_loc("lat")] = new_lat
        track.iloc[i, track.columns.get_loc("lon")] = new_lon
    return track, (track["timestamp"].iloc[start], track["timestamp"].iloc[start + n - 1])


def _inject_speed_spike(
    track: pd.DataFrame, config: InjectionConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, tuple[pd.Timestamp, pd.Timestamp]]:
    n = min(config.speed_spike_window_points, len(track) - 1)
    n = max(n, 1)
    start = rng.integers(0, max(1, len(track) - n))
    track = track.copy()
    for i in range(start + 1, start + n + 1):
        north_m = (track["lat"].iloc[i] - track["lat"].iloc[i - 1]) * 111_000.0
        east_m = (
            (track["lon"].iloc[i] - track["lon"].iloc[i - 1])
            * 111_000.0
            * np.cos(np.radians(track["lat"].iloc[i]))
        )
        new_lat, new_lon = _offset_point(
            track["lat"].iloc[i - 1],
            track["lon"].iloc[i - 1],
            north_m * config.speed_spike_multiplier,
            east_m * config.speed_spike_multiplier,
        )
        track.iloc[i, track.columns.get_loc("lat")] = new_lat
        track.iloc[i, track.columns.get_loc("lon")] = new_lon
    return track, (track["timestamp"].iloc[start], track["timestamp"].iloc[start + n])


def _inject_gap(
    track: pd.DataFrame, config: InjectionConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, tuple[pd.Timestamp, pd.Timestamp]]:
    n = min(config.gap_window_points, max(1, len(track) - 2))
    start = rng.integers(1, max(2, len(track) - n))
    before_ts = track["timestamp"].iloc[start - 1]
    kept = pd.concat([track.iloc[:start], track.iloc[start + n :]]).reset_index(drop=True)
    shift = pd.Timedelta(seconds=config.gap_extra_s)
    kept.loc[start:, "timestamp"] = kept.loc[start:, "timestamp"] + shift
    after_ts = kept["timestamp"].iloc[start] if start < len(kept) else before_ts
    return kept, (before_ts, after_ts)


_INJECTORS = {
    AnomalyType.LOITERING: _inject_loiter,
    AnomalyType.ROUTE_DEVIATION: _inject_deviate,
    AnomalyType.SPEED_ANOMALY: _inject_speed_spike,
    AnomalyType.TRANSMISSION_GAP: _inject_gap,
}


def inject_synthetic_anomalies(
    tracks: dict[str, pd.DataFrame],
    config: InjectionConfig | None = None,
) -> tuple[dict[str, pd.DataFrame], list[InjectedEvent]]:
    """For each of the four injectable categories, perturbs a documented
    fraction of tracks (each track perturbed by at most one category, so
    categories don't contaminate each other's ground truth). Returns the
    modified tracks and the list of injected events - the synthetic ground
    truth, labeled honestly as synthetic."""
    config = config or InjectionConfig()
    rng = np.random.default_rng(config.seed)
    track_ids = list(tracks.keys())
    rng.shuffle(track_ids)

    categories = list(_INJECTORS.keys())
    n_per_category = max(1, int(len(track_ids) * config.injection_fraction / len(categories)))

    modified = dict(tracks)
    events = []
    cursor = 0
    for category in categories:
        chosen = track_ids[cursor : cursor + n_per_category]
        cursor += n_per_category
        injector = _INJECTORS[category]
        for track_id in chosen:
            if len(tracks[track_id]) < 3:
                continue
            new_track, (start_ts, end_ts) = injector(tracks[track_id], config, rng)
            modified[track_id] = new_track
            events.append(
                InjectedEvent(
                    track_id=track_id, anomaly_type=category, start_ts=start_ts, end_ts=end_ts
                )
            )
    return modified, events


def evaluate_category(
    predicted: list[AnomalyRecord],
    injected_events: list[InjectedEvent],
    anomaly_type: AnomalyType,
) -> dict[str, float]:
    """PR-AUC / precision@K / event-level recall for one category.
    `predicted` should be the full set of records this category's detector
    produced (one per track) - "does the score the detector assigns
    distinguish a track the simulator perturbed from one it didn't," not a
    measure of real-world anomaly detection."""
    injected_track_ids = {e.track_id for e in injected_events if e.anomaly_type == anomaly_type}
    records = [r for r in predicted if r.anomaly_type == anomaly_type]

    y_true = np.array([1 if r.track_id in injected_track_ids else 0 for r in records])
    y_score = np.array([r.score for r in records])

    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        pr_auc = float("nan")  # undefined without both classes present
    else:
        pr_auc = float(average_precision_score(y_true, y_score))

    k = int(y_true.sum())
    if k == 0:
        precision_at_k = float("nan")
    else:
        top_k_idx = np.argsort(-y_score)[:k]
        precision_at_k = float(y_true[top_k_idx].mean())

    recovered = {
        r.track_id
        for r in records
        if r.track_id in injected_track_ids and r.review_recommended
    }
    event_level_recall = (
        len(recovered) / len(injected_track_ids) if injected_track_ids else float("nan")
    )

    return {
        "pr_auc": pr_auc,
        "precision_at_k": precision_at_k,
        "event_level_recall": event_level_recall,
        "n_injected": float(len(injected_track_ids)),
    }


@dataclass
class AisOnlyVsSarAisComparison:
    n_flipped_to_review: int
    n_flipped_away_from_review: int
    n_total: int
    flipped_det_ids: list[str] = field(default_factory=list)


def _score_unmatched_ais_only(
    records: list[UnmatchedDetectionRecord],
    sar_by_det_id: dict[str, SarObservation],
    config: UnmatchedScoringConfig,
) -> list[AnomalyRecord]:
    """AIS-only ablation of category 1: scores each detection from its own
    SAR score and environment alone, withholding Module C's reason/margin
    evidence entirely (every detection treated as equally "uncertain" about
    why it's unmatched) - isolates what the association evidence adds."""
    from marlin.anomaly.schemas import AnomalyRecord as _Record
    from marlin.anomaly.schemas import AnomalyType as _Type

    output = []
    for record in records:
        sar_obs = sar_by_det_id[record.det_id]
        reliability = _environmental_reliability(sar_obs, config)
        raw_score = config.w_detection_score * sar_obs.score + (
            1.0 - config.w_detection_score
        ) * 0.5  # a neutral prior standing in for the withheld reason/margin terms
        score = float(np.clip(raw_score * reliability, 0.0, 1.0))
        output.append(
            _Record(
                anomaly_type=_Type.AIS_UNMATCHED,
                scene_id=sar_obs.scene_id,
                det_id=record.det_id,
                time=sar_obs.time,
                lon=sar_obs.lon,
                lat=sar_obs.lat,
                score=score,
                confidence=reliability,
                review_recommended=score >= config.review_threshold,
                evidence=[
                    f"AIS-only scoring: detection score {sar_obs.score:.2f}, "
                    "association evidence withheld for this comparison"
                ],
                contributing_features={"detection_score": sar_obs.score},
            )
        )
    return output


def compare_ais_only_vs_sar_ais(
    unmatched_records: list[UnmatchedDetectionRecord],
    sar_by_det_id: dict[str, SarObservation],
    cost_matrix: np.ndarray,
    det_ids: list[str],
    config: UnmatchedScoringConfig | None = None,
) -> AisOnlyVsSarAisComparison:
    """Hypothesis 4's evidence: does adding SAR-derived association evidence
    (reason, margin) change which detections get flagged, relative to
    scoring from the detection alone? This synthetic setup can only show
    that the evidence *changes* the flag, never that it makes the flag more
    *correct* - there is no independent ground truth for review-worthiness
    here."""
    from marlin.anomaly.unmatched_scoring import score_unmatched

    config = config or UnmatchedScoringConfig()
    with_evidence = score_unmatched(unmatched_records, sar_by_det_id, cost_matrix, det_ids, config)
    ais_only = _score_unmatched_ais_only(unmatched_records, sar_by_det_id, config)

    with_evidence_by_id = {r.det_id: r.review_recommended for r in with_evidence}
    ais_only_by_id = {r.det_id: r.review_recommended for r in ais_only}

    flipped_to_review = []
    flipped_away = []
    for det_id in with_evidence_by_id:
        if with_evidence_by_id[det_id] and not ais_only_by_id[det_id]:
            flipped_to_review.append(det_id)
        elif not with_evidence_by_id[det_id] and ais_only_by_id[det_id]:
            flipped_away.append(det_id)

    return AisOnlyVsSarAisComparison(
        n_flipped_to_review=len(flipped_to_review),
        n_flipped_away_from_review=len(flipped_away),
        n_total=len(with_evidence_by_id),
        flipped_det_ids=flipped_to_review + flipped_away,
    )
