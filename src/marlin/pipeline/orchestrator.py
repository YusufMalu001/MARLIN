"""End-to-end run orchestration: SAR detect -> AIS clean/track -> associate
(Method 3, `UncertaintyAwareAssociator`) -> anomaly scoring (all 5
categories) -> output (GeoJSON/CSV/map.html/run_summary.json).

Two entry points share one tail (`_finish_pipeline`):
- `run_from_scenario`: a simulated `ScenarioResult` (real xView3 vessel
  positions, synthetic AIS + detections) - the realistic, demoable path,
  since no real AIS file exists in this repo today (see PROGRESS.md).
- `run_from_real_scene`: a real SAR scene plus an optional real AIS CSV.
  Raises a clear error if no AIS file is given, rather than silently
  falling back to simulation - honest about what this repo can actually
  run today.
"""

from __future__ import annotations

import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from marlin.ais.cleaning import clean_messages
from marlin.ais.loader import load_ais_csv
from marlin.ais.tracks import build_tracks
from marlin.anomaly.loitering import score_loitering
from marlin.anomaly.output import write_anomalies_csv, write_anomalies_geojson
from marlin.anomaly.route_deviation import score_route_deviation
from marlin.anomaly.schemas import AnomalyRecord
from marlin.anomaly.speed_anomaly import score_speed_anomaly
from marlin.anomaly.transmission_gap import score_transmission_gaps
from marlin.anomaly.unmatched_scoring import score_unmatched
from marlin.data.observations import (
    VesselClass,
    ais_observations_from_tracks,
    classify_length,
    sar_observations_from_detections,
)
from marlin.fusion.simulate import ScenarioResult
from marlin.fusion.uncertainty_aware_associator import UncertaintyAwareAssociator
from marlin.pipeline.config import RunConfig
from marlin.pipeline.schemas import RunSummary
from marlin.sar.detect import detect_scene
from marlin.viz.map_builder import build_map

logger = logging.getLogger(__name__)

_DETECTION_COLUMNS = (
    "det_id",
    "scene_id",
    "lon",
    "lat",
    "score",
    "acquisition_time",
    "est_length_m",
    "pos_uncertainty_m",
)


def _write_detections_geojson(detections_df: pd.DataFrame, path: Path) -> None:
    import geopandas as gpd
    from shapely.geometry import Point

    geometry = [Point(row.lon, row.lat) for row in detections_df.itertuples()]
    cols = [c for c in _DETECTION_COLUMNS if c in detections_df.columns]
    gdf = gpd.GeoDataFrame(detections_df[cols], geometry=geometry, crs="EPSG:4326")
    gdf.to_file(path, driver="GeoJSON")


def _finish_pipeline(
    detections_df: pd.DataFrame,
    ais_messages: pd.DataFrame,
    vessel_class_by_track: dict[str, VesselClass],
    scene_id: str,
    mode: str,
    config: RunConfig,
    config_path: Path,
    out_dir: Path,
) -> RunSummary:
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("scene=%s mode=%s: %d SAR detections", scene_id, mode, len(detections_df))

    cleaned = clean_messages(ais_messages) if not ais_messages.empty else ais_messages
    tracks = build_tracks(cleaned) if not cleaned.empty else {}
    logger.info("built %d AIS tracks", len(tracks))

    sar_obs = sar_observations_from_detections(detections_df)
    sar_by_det_id = {o.det_id: o for o in sar_obs}
    # A real scene's own acquisition_time is None whenever its scene_id isn't
    # in marlin.data.scene_mapping's lookup (most real xView3 scene_ids don't
    # embed a parseable date themselves). Falling back to now() here would be
    # wrong, not just imprecise: it silently extrapolates every AIS track
    # from its own (possibly years-old) timestamps out to today, producing
    # wild, meaningless positions rather than a visible failure - caught by
    # a regression test showing an out-of-range projection center. Falling
    # back to the AIS data's own median timestamp instead keeps any
    # necessary extrapolation small and within the data's real time range.
    query_time = pd.Timestamp.now(tz="UTC")
    if len(detections_df):
        candidate = pd.Timestamp(detections_df["acquisition_time"].iloc[0])
        if pd.notna(candidate):
            query_time = candidate
        elif not cleaned.empty:
            query_time = pd.Timestamp(cleaned["timestamp"].median())
    ais_obs = ais_observations_from_tracks(tracks, query_time)

    logger.info("associating %d detections with %d tracks", len(sar_obs), len(tracks))
    output = UncertaintyAwareAssociator().associate(sar_obs, ais_obs)
    n_ambiguous = sum(1 for m in output.matches if m.ambiguous)
    n_matched = len(output.matches) - n_ambiguous
    n_unmatched = len(output.unmatched_detections)
    logger.info(
        "association: %d matched, %d ambiguous, %d unmatched", n_matched, n_ambiguous, n_unmatched
    )

    logger.info("scoring anomalies across all 5 categories")
    anomalies: list[AnomalyRecord] = []
    if output.unmatched_detections:
        anomalies.extend(
            score_unmatched(
                output.unmatched_detections, sar_by_det_id, output.cost_matrix, output.det_ids
            )
        )
    anomalies.extend(score_loitering(tracks, scene_id, vessel_class_by_track))
    anomalies.extend(score_route_deviation(tracks, scene_id))
    anomalies.extend(score_speed_anomaly(tracks, scene_id, vessel_class_by_track))
    anomalies.extend(score_transmission_gaps(tracks, scene_id))

    n_anomalies_by_category: dict[str, int] = {}
    for record in anomalies:
        key = str(record.anomaly_type)
        n_anomalies_by_category[key] = n_anomalies_by_category.get(key, 0) + 1

    logger.info("writing outputs to %s", out_dir)
    _write_detections_geojson(detections_df, out_dir / "detections.geojson")
    pd.DataFrame([m.model_dump() for m in output.matches]).to_csv(
        out_dir / "associations.csv", index=False
    )
    pd.DataFrame([u.model_dump() for u in output.unmatched_detections]).to_csv(
        out_dir / "unmatched.csv", index=False
    )
    write_anomalies_csv(anomalies, out_dir / "anomalies.csv")
    write_anomalies_geojson(anomalies, out_dir / "anomalies.geojson")
    shutil.copy(config_path, out_dir / "config.yaml")

    summary = RunSummary(
        run_id=config.run_id,
        scene_id=scene_id,
        mode=mode,
        n_detections=len(detections_df),
        n_tracks=len(tracks),
        n_matched=n_matched,
        n_unmatched=n_unmatched,
        n_ambiguous=n_ambiguous,
        n_anomalies_by_category=n_anomalies_by_category,
        generated_at=datetime.now(UTC),
    )
    (out_dir / "run_summary.json").write_text(summary.model_dump_json(indent=2))

    map_path = build_map(
        sar_obs, ais_obs, tracks, output.matches, output.unmatched_detections, anomalies,
        out_dir / "map.html",
    )
    logger.info("wrote %s", map_path)

    return summary


def run_from_scenario(
    result: ScenarioResult, config: RunConfig, config_path: Path, out_dir: Path
) -> RunSummary:
    length_by_det_id = dict(
        zip(result.detections["det_id"], result.detections["est_length_m"], strict=True)
    )
    vessel_class_by_track: dict[str, VesselClass] = {}
    for row in result.ground_truth.itertuples():
        if pd.notna(row.mmsi):
            vessel_class_by_track[row.mmsi] = classify_length(length_by_det_id.get(row.det_id))

    return _finish_pipeline(
        detections_df=result.detections,
        ais_messages=result.ais_messages,
        vessel_class_by_track=vessel_class_by_track,
        scene_id=result.scene_id,
        mode="demo",
        config=config,
        config_path=config_path,
        out_dir=out_dir,
    )


def run_from_real_scene(
    scene_id: str,
    split: str,
    ais_path: Path | None,
    config: RunConfig,
    config_path: Path,
    out_dir: Path,
    weights_path: str | None = None,
) -> RunSummary:
    if ais_path is None:
        raise FileNotFoundError(
            "marlin run requires a real AIS CSV via --ais (no real AIS file ships with "
            "this repo - see PROGRESS.md; use `marlin demo` for a fully simulated run)."
        )
    if not ais_path.exists():
        raise FileNotFoundError(f"AIS file not found: {ais_path}")

    logger.info("detecting vessels in scene %s (split=%s)", scene_id, split)
    detections = detect_scene(scene_id, split, config, weights_path)
    detections_df = pd.DataFrame.from_records(
        [d.model_dump() for d in detections], columns=list(_DETECTION_COLUMNS)
    )

    ais_messages = load_ais_csv(ais_path)

    return _finish_pipeline(
        detections_df=detections_df,
        ais_messages=ais_messages,
        vessel_class_by_track={},
        scene_id=scene_id,
        mode="real",
        config=config,
        config_path=config_path,
        out_dir=out_dir,
    )
