"""Controlled SAR-AIS scenario simulator — generates AIS tracks consistent
with xView3 ground-truth vessel positions, so module C's association logic
can be evaluated against KNOWN ground truth.

xView3 does not ship real AIS trajectories alongside its SAR labels, so
there is no way to validate association against real paired data today.
This module is a SIMULATION-BASED BENCHMARK ONLY: it builds a plausible AIS
track around each real ground-truth vessel position, with configurable
noise, gaps, and timing offsets. Real-AIS validation (matching genuine AIS
broadcast data to real SAR scenes) is a separate, not-yet-started stage —
never report numbers from this module as real-world association
performance.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from marlin.ais.geo import offset_latlon
from marlin.data.observations import VesselClass, classify_length

DEFAULT_SPEED_RANGE_BY_CLASS_MPS: dict[str, tuple[float, float]] = {
    "small": (1.0, 6.0),
    "medium": (3.0, 10.0),
    "large": (4.0, 14.0),
    "unknown": (1.0, 8.0),
}


@dataclass(frozen=True)
class SimulationConfig:
    seed: int = 0
    # Fraction of real ground-truth vessels given a simulated AIS track; the
    # rest are the TRUE unmatched (ground-truth reason "no_ais_available").
    ais_equipped_fraction: float = 0.7
    position_noise_sigma_m: float = 30.0
    course_noise_deg_sigma: float = 5.0
    speed_noise_frac: float = 0.05
    # AIS reports more often at higher speed (SOTDMA-style), interpolated
    # between these two bounds by the track's own sampled speed — not a
    # real protocol implementation, a documented approximation of its shape.
    reporting_interval_s_range: tuple[float, float] = (2.0, 180.0)
    gap_probability: float = 0.1
    gap_length_s_range: tuple[float, float] = (300.0, 3600.0)
    # SAR acquisition is effectively instantaneous; AIS reports rarely land
    # exactly then. This is the offset between acquisition time and the
    # nearest simulated AIS report.
    timing_offset_s_sigma: float = 30.0
    speed_mps_range_by_class: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_SPEED_RANGE_BY_CLASS_MPS)
    )
    # >1.0 adds extra vessels clustered near real ones, to create dense,
    # nearest-neighbor-ambiguous scenarios.
    vessel_density_multiplier: float = 1.0
    density_cluster_radius_m: float = 300.0
    # Extra AIS tracks with no SAR detection at all (missed detections).
    ais_only_fraction: float = 0.0
    # Extra SAR detections with no ground-truth vessel at all (false
    # positives / non-vessels), as a fraction of the vessel count.
    sar_false_positive_rate: float = 0.0
    track_half_window_points: int = 6
    # A documented constant, not a measured value: the simulator has no
    # real detector behind it, so this stands in for
    # `SARDetection.pos_uncertainty_m` just well enough that simulated
    # detections match the real detections-file schema and flow through
    # `marlin.data.observations.sar_observations_from_detections` unchanged.
    sar_sigma_m: float = 50.0


PRESETS: dict[str, SimulationConfig] = {
    "sparse_easy": SimulationConfig(
        seed=1,
        ais_equipped_fraction=0.9,
        position_noise_sigma_m=10.0,
        timing_offset_s_sigma=5.0,
        vessel_density_multiplier=1.0,
        sar_false_positive_rate=0.05,
        ais_only_fraction=0.05,
    ),
    "sparse_hard": SimulationConfig(
        seed=2,
        ais_equipped_fraction=0.6,
        position_noise_sigma_m=80.0,
        timing_offset_s_sigma=60.0,
        vessel_density_multiplier=1.0,
        sar_false_positive_rate=0.2,
        ais_only_fraction=0.2,
    ),
    "dense_easy": SimulationConfig(
        seed=3,
        ais_equipped_fraction=0.9,
        position_noise_sigma_m=10.0,
        timing_offset_s_sigma=5.0,
        vessel_density_multiplier=3.0,
        density_cluster_radius_m=150.0,
        sar_false_positive_rate=0.05,
        ais_only_fraction=0.05,
    ),
    "dense_hard": SimulationConfig(
        seed=4,
        ais_equipped_fraction=0.6,
        position_noise_sigma_m=80.0,
        timing_offset_s_sigma=60.0,
        vessel_density_multiplier=3.0,
        density_cluster_radius_m=80.0,
        sar_false_positive_rate=0.2,
        ais_only_fraction=0.2,
    ),
    "time_offset_stress": SimulationConfig(
        seed=5,
        ais_equipped_fraction=0.9,
        position_noise_sigma_m=20.0,
        timing_offset_s_sigma=600.0,
        vessel_density_multiplier=1.0,
        sar_false_positive_rate=0.05,
        ais_only_fraction=0.05,
    ),
}


@dataclass
class ScenarioResult:
    scene_id: str
    detections: pd.DataFrame
    ais_messages: pd.DataFrame
    ground_truth: pd.DataFrame
    config: SimulationConfig


def _apply_density_multiplier(
    vessels: pd.DataFrame, config: SimulationConfig, rng: np.random.Generator
) -> pd.DataFrame:
    if config.vessel_density_multiplier <= 1.0 or vessels.empty:
        return vessels.reset_index(drop=True)

    n_extra = round((config.vessel_density_multiplier - 1.0) * len(vessels))
    extra_rows = []
    for _ in range(n_extra):
        base = vessels.iloc[int(rng.integers(0, len(vessels)))]
        lat, lon = offset_latlon(
            base["detect_lat"],
            base["detect_lon"],
            float(rng.normal(0.0, config.density_cluster_radius_m)),
            float(rng.normal(0.0, config.density_cluster_radius_m)),
        )
        new_row = base.copy()
        new_row["detect_lat"] = lat
        new_row["detect_lon"] = lon
        extra_rows.append(new_row)

    if not extra_rows:
        return vessels.reset_index(drop=True)
    return pd.concat([vessels, pd.DataFrame(extra_rows)], ignore_index=True)


def _reporting_interval_s(
    speed_mps: float, max_speed_mps: float, config: SimulationConfig, rng: np.random.Generator
) -> float:
    lo, hi = config.reporting_interval_s_range
    frac_speed = 0.0 if max_speed_mps <= 0 else min(speed_mps / max_speed_mps, 1.0)
    base = hi - frac_speed * (hi - lo)  # faster -> shorter interval
    interval = base * float(rng.uniform(0.8, 1.2))
    if rng.random() < config.gap_probability:
        interval += float(rng.uniform(*config.gap_length_s_range))
    return interval


def _ais_point(
    mmsi: str, timestamp: datetime, lat: float, lon: float, speed_mps: float, heading_deg: float
) -> dict:
    knots_per_mps = 1.943_844
    return {
        "mmsi": mmsi,
        "timestamp": timestamp,
        "lat": lat,
        "lon": lon,
        "sog_knots": speed_mps * knots_per_mps,
        "cog_deg": heading_deg % 360.0,
        "heading_deg": heading_deg % 360.0,
        "nav_status": "under way using engine",
        "source": "simulated",
    }


def _generate_track(
    mmsi: str,
    center_lon: float,
    center_lat: float,
    acquisition_time: datetime,
    vessel_class: VesselClass,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """A constant-velocity (plus small per-step noise) AIS track around a
    ground-truth vessel position, anchored at `acquisition_time + a
    timing offset` rather than exactly at `acquisition_time`."""
    speed_range = config.speed_mps_range_by_class.get(
        vessel_class.value, DEFAULT_SPEED_RANGE_BY_CLASS_MPS["unknown"]
    )
    speed = float(rng.uniform(*speed_range))
    heading_deg = float(rng.uniform(0.0, 360.0))
    _, max_speed = max(config.speed_mps_range_by_class.values(), key=lambda r: r[1])

    timing_offset_s = float(rng.normal(0.0, config.timing_offset_s_sigma))
    anchor_time = acquisition_time + timedelta(seconds=timing_offset_s)
    # Back out the anchor's position from the known ground-truth position
    # at acquisition_time, via the same constant-velocity model.
    heading_rad = math.radians(heading_deg)
    north_mps, east_mps = speed * math.cos(heading_rad), speed * math.sin(heading_rad)
    anchor_lat, anchor_lon = offset_latlon(
        center_lat, center_lon, -north_mps * timing_offset_s, -east_mps * timing_offset_s
    )

    def _noisy_point(t: datetime, lat: float, lon: float) -> dict:
        noisy_lat, noisy_lon = lat, lon
        if config.position_noise_sigma_m > 0:
            noisy_lat, noisy_lon = offset_latlon(
                noisy_lat,
                noisy_lon,
                float(rng.normal(0.0, config.position_noise_sigma_m)),
                float(rng.normal(0.0, config.position_noise_sigma_m)),
            )
        return _ais_point(mmsi, t, noisy_lat, noisy_lon, speed, heading_deg)

    points = [_noisy_point(anchor_time, anchor_lat, anchor_lon)]
    for direction in (1, -1):
        t, lat, lon = anchor_time, anchor_lat, anchor_lon
        for _ in range(config.track_half_window_points):
            interval = _reporting_interval_s(speed, max_speed, config, rng)
            step_heading = heading_deg + float(rng.normal(0.0, config.course_noise_deg_sigma))
            step_speed = speed * (1.0 + float(rng.normal(0.0, config.speed_noise_frac)))
            step_rad = math.radians(step_heading)
            step_north = step_speed * math.cos(step_rad) * direction
            step_east = step_speed * math.sin(step_rad) * direction
            t = t + timedelta(seconds=interval * direction)
            lat, lon = offset_latlon(lat, lon, step_north * interval, step_east * interval)
            points.append(_noisy_point(t, lat, lon))

    return pd.DataFrame.from_records(points).sort_values("timestamp").reset_index(drop=True)


def generate_scenario(
    vessels: pd.DataFrame,
    acquisition_time: datetime,
    config: SimulationConfig,
) -> ScenarioResult:
    """`vessels` must have `scene_id`, `detect_lon`, `detect_lat`, and
    optionally `vessel_length_m` — the real xView3 label columns, already
    filtered by the caller to the ground-truth vessels this scenario should
    be built from (e.g. `is_vessel == True`)."""
    rng = np.random.default_rng(config.seed)
    scene_id = str(vessels["scene_id"].iloc[0]) if len(vessels) else "sim_scene"

    all_vessels = _apply_density_multiplier(vessels, config, rng)

    detection_rows: list[dict] = []
    ais_tracks: list[pd.DataFrame] = []
    ground_truth_rows: list[dict] = []

    for i, row in enumerate(all_vessels.itertuples()):
        det_id = f"{scene_id}_{i}"
        length_m = getattr(row, "vessel_length_m", None)
        vessel_class = classify_length(length_m)

        detection_rows.append(
            {
                "det_id": det_id,
                "scene_id": scene_id,
                "lon": row.detect_lon,
                "lat": row.detect_lat,
                "score": float(rng.uniform(0.6, 0.99)),
                "pos_uncertainty_m": config.sar_sigma_m,
                "acquisition_time": acquisition_time,
                "est_length_m": length_m,
            }
        )

        if rng.random() < config.ais_equipped_fraction:
            mmsi = f"SIM{i:06d}"
            ais_tracks.append(
                _generate_track(
                    mmsi,
                    row.detect_lon,
                    row.detect_lat,
                    acquisition_time,
                    vessel_class,
                    config,
                    rng,
                )
            )
            ground_truth_rows.append({"det_id": det_id, "mmsi": mmsi, "reason": None})
        else:
            ground_truth_rows.append(
                {"det_id": det_id, "mmsi": None, "reason": "no_ais_available"}
            )

    n_ais_only = round(config.ais_only_fraction * len(all_vessels))
    for j in range(n_ais_only):
        base_idx = int(rng.integers(0, len(all_vessels))) if len(all_vessels) else None
        if base_idx is None:
            break
        base = all_vessels.iloc[base_idx]
        lat, lon = offset_latlon(
            base["detect_lat"],
            base["detect_lon"],
            float(rng.normal(0.0, config.density_cluster_radius_m)),
            float(rng.normal(0.0, config.density_cluster_radius_m)),
        )
        mmsi = f"SIMGHOST{j:06d}"
        ais_tracks.append(
            _generate_track(mmsi, lon, lat, acquisition_time, VesselClass.UNKNOWN, config, rng)
        )

    n_fp = round(config.sar_false_positive_rate * len(all_vessels))
    for k in range(n_fp):
        base_idx = int(rng.integers(0, len(all_vessels))) if len(all_vessels) else None
        if base_idx is None:
            break
        base = all_vessels.iloc[base_idx]
        lat, lon = offset_latlon(
            base["detect_lat"],
            base["detect_lon"],
            float(rng.normal(0.0, config.density_cluster_radius_m * 2)),
            float(rng.normal(0.0, config.density_cluster_radius_m * 2)),
        )
        det_id = f"{scene_id}_fp{k}"
        detection_rows.append(
            {
                "det_id": det_id,
                "scene_id": scene_id,
                "lon": lon,
                "lat": lat,
                "score": float(rng.uniform(0.1, 0.5)),
                "pos_uncertainty_m": config.sar_sigma_m,
                "acquisition_time": acquisition_time,
                "est_length_m": None,
            }
        )
        ground_truth_rows.append({"det_id": det_id, "mmsi": None, "reason": "non_vessel"})

    ais_columns = [
        "mmsi", "timestamp", "lat", "lon", "sog_knots", "cog_deg", "heading_deg",
        "nav_status", "source",
    ]
    if ais_tracks:
        ais_df = pd.concat(ais_tracks, ignore_index=True)
    else:
        ais_df = pd.DataFrame(columns=ais_columns)

    return ScenarioResult(
        scene_id=scene_id,
        detections=pd.DataFrame(detection_rows),
        ais_messages=ais_df,
        ground_truth=pd.DataFrame(ground_truth_rows),
        config=config,
    )


def median_nn_distance_m(detections: pd.DataFrame) -> float | None:
    """Median nearest-neighbor distance between SAR detections, in metres —
    the metric the density knob is meant to move. `None` when fewer than 2
    detections exist (no neighbor to measure).

    Vectorized (numpy, not a Python-level double loop): a naive O(n^2)
    double loop over `haversine_distance_m` took minutes on a real scene's
    ~500+ vessels (see PROGRESS.md) - this does the same O(n^2) pairwise
    comparisons, but as array operations.
    """
    if len(detections) < 2:
        return None
    lats = np.radians(detections["lat"].to_numpy())
    lons = np.radians(detections["lon"].to_numpy())

    d_lat = lats[:, None] - lats[None, :]
    d_lon = lons[:, None] - lons[None, :]
    a = (
        np.sin(d_lat / 2) ** 2
        + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(d_lon / 2) ** 2
    )
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    distances = 6_371_000.0 * c
    np.fill_diagonal(distances, np.inf)
    return float(np.median(distances.min(axis=1)))


def summarize(result: ScenarioResult) -> dict:
    n_matches = (result.ground_truth["mmsi"].notna()).sum()
    n_unmatched = (result.ground_truth["mmsi"].isna()).sum()
    return {
        "scene_id": result.scene_id,
        "n_detections": len(result.detections),
        "n_ais_tracks": result.ais_messages["mmsi"].nunique() if len(result.ais_messages) else 0,
        "n_true_matches": int(n_matches),
        "n_true_unmatched": int(n_unmatched),
        "median_nn_distance_m": median_nn_distance_m(result.detections),
    }


def write_scenario(result: ScenarioResult, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result.detections.to_parquet(out_dir / "detections.parquet", index=False)
    result.ais_messages.to_parquet(out_dir / "ais.parquet", index=False)
    result.ground_truth.to_csv(out_dir / "ground_truth.csv", index=False)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(asdict(result.config), f)


def run_preset(
    preset_name: str, vessels: pd.DataFrame, acquisition_time: datetime, out_dir: Path
) -> dict:
    config = PRESETS[preset_name]
    result = generate_scenario(vessels, acquisition_time, config)
    write_scenario(result, Path(out_dir) / preset_name)
    return summarize(result)
