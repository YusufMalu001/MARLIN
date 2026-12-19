"""Substitutes a real trained detector's output for the simulator's
synthetic detections in an otherwise-simulated scenario, so the P7
association ablations can be re-run against real detector output instead
of only simulated ones.

`marlin.fusion.simulate.generate_scenario` couples synthetic-detection and
synthetic-AIS generation into one call. There is no real paired AIS file in
this repo (see PROGRESS.md), so AIS stays simulated; only the *detections*
are replaced with the real detector's real output on the real scene, via a
greedy nearest-position match back onto the simulator's own ground-truth
vessel positions (which carry no positional noise - confirmed in
`simulate.py` - so matching the real detector's real, noisy positions back
onto them is a meaningful real-vs-ground-truth comparison, not circular).
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from marlin.ais.geo import haversine_distance_m
from marlin.ais.tracks import build_tracks
from marlin.data.observations import (
    ais_observations_from_tracks,
    ais_observations_nearest_point,
    sar_observations_from_detections,
)
from marlin.eval.harness import ScenarioBundle
from marlin.fusion.simulate import ScenarioResult, SimulationConfig, generate_scenario
from marlin.sar.schemas import SARDetection


def match_detections_to_ground_truth(
    detections: list[SARDetection],
    gt_positions: pd.DataFrame,
    max_gate_m: float,
) -> dict[str, str]:
    """Greedy nearest-position match: each ground-truth vessel claimed by at
    most one real detection, each real detection claimed by at most one
    ground-truth vessel, only within `max_gate_m`. Returns `{real_det_id:
    gt_det_id}` for matched pairs only - an unmatched real detection is a
    real false positive; an unmatched `gt_positions` row is a real miss
    (both left for the caller to represent naturally, not special-cased
    here). `gt_positions` needs `det_id`, `lon`, `lat` columns."""
    candidates: list[tuple[float, str, str]] = []
    for det in detections:
        for row in gt_positions.itertuples():
            distance_m = haversine_distance_m(det.lat, det.lon, row.lat, row.lon)
            if distance_m <= max_gate_m:
                candidates.append((distance_m, det.det_id, row.det_id))
    candidates.sort(key=lambda c: c[0])

    matched: dict[str, str] = {}
    claimed_real: set[str] = set()
    claimed_gt: set[str] = set()
    for _distance_m, real_det_id, gt_det_id in candidates:
        if real_det_id in claimed_real or gt_det_id in claimed_gt:
            continue
        matched[real_det_id] = gt_det_id
        claimed_real.add(real_det_id)
        claimed_gt.add(gt_det_id)
    return matched


def build_real_detection_bundle(
    real_detections: list[SARDetection],
    vessels: pd.DataFrame,
    acquisition_time: datetime,
    sim_config: SimulationConfig,
    match_gate_m: float = 1000.0,
) -> ScenarioBundle:
    """Simulated AIS + ground truth (for det_id<->mmsi linkage), but real
    SAR detections from the trained detector - matched back onto the
    simulated scenario's ground-truth positions so the existing
    `marlin.eval.harness` metrics work unchanged. `real_detections` is
    computed once per scene by the caller (via `marlin.sar.detect.
    detect_scene`) and reused across seeds/presets here, since detector
    inference is deterministic given fixed weights and doesn't need
    repeating per AIS-randomness seed."""
    sim_result: ScenarioResult = generate_scenario(vessels, acquisition_time, sim_config)

    gt_positions = sim_result.detections[["det_id", "lon", "lat"]].merge(
        sim_result.ground_truth[["det_id", "mmsi", "reason"]], on="det_id"
    )
    real_det_id_to_gt_det_id = match_detections_to_ground_truth(
        real_detections, gt_positions, match_gate_m
    )

    relabeled_rows = []
    for det in real_detections:
        gt_det_id = real_det_id_to_gt_det_id.get(det.det_id, det.det_id)
        relabeled_rows.append(
            {
                "det_id": gt_det_id,
                "scene_id": det.scene_id,
                "lon": det.lon,
                "lat": det.lat,
                "score": det.score,
                "pos_uncertainty_m": det.pos_uncertainty_m,
                "acquisition_time": det.acquisition_time,
                "est_length_m": det.est_length_m,
            }
        )
    real_detections_df = pd.DataFrame.from_records(
        relabeled_rows,
        columns=[
            "det_id",
            "scene_id",
            "lon",
            "lat",
            "score",
            "pos_uncertainty_m",
            "acquisition_time",
            "est_length_m",
        ],
    )

    sar_obs = sar_observations_from_detections(real_detections_df)
    # Always the caller's explicit acquisition_time, not derived from the
    # real detections: a real scene's own `acquisition_time` is frequently
    # None (xView3 scene IDs rarely encode a parseable date - the same
    # reason scripts/run_anomaly_eval.py hardcodes its own ACQUISITION_TIME
    # rather than reading one from real detections).
    query_time = pd.Timestamp(acquisition_time)
    tracks = (
        build_tracks(sim_result.ais_messages) if not sim_result.ais_messages.empty else {}
    )
    return ScenarioBundle(
        sar_obs=sar_obs,
        ais_obs_motion=ais_observations_from_tracks(tracks, query_time),
        ais_obs_nearest=ais_observations_nearest_point(tracks, query_time),
        ground_truth=sim_result.ground_truth,
    )
