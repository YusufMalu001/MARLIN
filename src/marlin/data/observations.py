"""Vessel observation normalization: `SarObservation` and `AisObservation`
give module C's association engine a single schema regardless of source
(real detections, oracle fallback detections, real/synthetic AIS tracks),
with geometry projected into a local metric CRS so distance math is in
metres rather than lon/lat degrees.

`align_to_sar()` (the GFW-style AIS reprocessing pipeline — movingpandas
Trajectory, qc_flags, dead-reckoning — described in PROGRESS.md as still
pending) does not exist yet. `ais_observations_from_tracks` below is built
against the AIS module that *does* exist today
(`marlin.ais.interpolate.interpolate_position`), which already aligns a
track to an arbitrary query time (e.g. a SAR scene's acquisition time) and
carries a `method`/`uncertainty_m` pair — functionally the same shape
`align_to_sar()`'s output will have. Once that function lands, only this
converter needs to change; `AisObservation` itself should not.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

import pandas as pd
import pyproj
from pydantic import BaseModel, ConfigDict

from marlin.ais.geo import velocity_vector_mps
from marlin.ais.interpolate import interpolate_position
from marlin.ais.schemas import InterpolationMethod

# Coarse length classes used for AIS/SAR class-compatibility checks. Not a
# claim about real vessel-class taxonomies — a deliberately simple 3-bucket
# scheme, documented as such.
_LENGTH_CLASS_BOUNDS_M = (20.0, 100.0)


class VesselClass(StrEnum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    UNKNOWN = "unknown"


_CLASS_ORDER = (VesselClass.SMALL, VesselClass.MEDIUM, VesselClass.LARGE)

# Coarse mapping from common AIS "ship and cargo type" codes (ITU-R M.1371)
# to the same 3-bucket scheme. Deliberately partial: anything not listed
# (including codes this project has never seen in a real feed) maps to
# UNKNOWN rather than guessing.
AIS_TYPE_CODE_TO_CLASS: dict[int, VesselClass] = {
    30: VesselClass.SMALL,  # fishing
    36: VesselClass.SMALL,  # sailing
    37: VesselClass.SMALL,  # pleasure craft
    **{code: VesselClass.MEDIUM for code in range(60, 70)},  # passenger
    **{code: VesselClass.LARGE for code in range(70, 90)},  # cargo / tanker
}


def classify_length(length_m: float | None) -> VesselClass:
    """Buckets a length in metres into `VesselClass`. `None` (or NaN —
    pandas' spelling of a missing float, e.g. from a label row with no
    `vessel_length_m`) maps to UNKNOWN, not to a guessed bucket."""
    if length_m is None or length_m != length_m:  # NaN != NaN
        return VesselClass.UNKNOWN
    small_max, medium_max = _LENGTH_CLASS_BOUNDS_M
    if length_m < small_max:
        return VesselClass.SMALL
    if length_m < medium_max:
        return VesselClass.MEDIUM
    return VesselClass.LARGE


def classify_ais_type_code(type_code: int | None) -> VesselClass:
    if type_code is None:
        return VesselClass.UNKNOWN
    return AIS_TYPE_CODE_TO_CLASS.get(type_code, VesselClass.UNKNOWN)


def class_compatibility(a: VesselClass, b: VesselClass) -> float | None:
    """Compatibility of two coarse vessel classes, in [0, 1].

    `None` means "missing information" (either class is UNKNOWN) — this is
    deliberately distinct from a known, low compatibility score (0.0), per
    the task's requirement that missing and incompatible not be conflated.
    """
    if a is VesselClass.UNKNOWN or b is VesselClass.UNKNOWN:
        return None
    if a is b:
        return 1.0
    gap = abs(_CLASS_ORDER.index(a) - _CLASS_ORDER.index(b))
    if gap == 1:
        return 0.5
    return 0.0


class LocalProjector:
    """Projects lon/lat into a local metric (azimuthal equidistant) plane
    centred on a reference point. Accurate to sub-metre round trips at the
    regional (single-scene) scale this project uses it for — not a
    general-purpose, long-range projection."""

    def __init__(self, center_lon: float, center_lat: float):
        self.center_lon = center_lon
        self.center_lat = center_lat
        proj4 = f"+proj=aeqd +lat_0={center_lat} +lon_0={center_lon} +datum=WGS84 +units=m +no_defs"
        self._to_xy = pyproj.Transformer.from_crs("EPSG:4326", proj4, always_xy=True)
        self._to_lonlat = pyproj.Transformer.from_crs(proj4, "EPSG:4326", always_xy=True)

    def to_local_xy(self, lon: float, lat: float) -> tuple[float, float]:
        x, y = self._to_xy.transform(lon, lat)
        return x, y

    def to_lonlat(self, x: float, y: float) -> tuple[float, float]:
        lon, lat = self._to_lonlat.transform(x, y)
        return lon, lat


class SarObservation(BaseModel):
    """A SAR detection, normalized for association. `sigma_m` is a scalar
    position-uncertainty radius (metres) rather than a full 2x2 covariance —
    a deliberate simplification matching `SARDetection.pos_uncertainty_m`
    elsewhere in this project; revisit if anisotropic uncertainty ever
    matters (e.g. along-track vs cross-track SAR geolocation error)."""

    model_config = ConfigDict(frozen=True)

    det_id: str
    scene_id: str
    lon: float
    lat: float
    # None when the source scene has no parseable acquisition timestamp —
    # true for every real xView3 "tiny set" scene so far (see PROGRESS.md:
    # their scene IDs are opaque hex strings, not date-encoded).
    time: datetime | None
    score: float
    sigma_m: float
    est_length_m: float | None = None
    heading_est: float | None = None
    wind_speed: float | None = None
    wind_dir: float | None = None
    distance_to_shore_km: float | None = None

    def to_local_xy(self, projector: LocalProjector) -> tuple[float, float]:
        return projector.to_local_xy(self.lon, self.lat)


class AisObservation(BaseModel):
    """An AIS track's position aligned to a query time, normalized for
    association. See the module docstring: built against
    `marlin.ais.interpolate`, not the not-yet-built `align_to_sar()`."""

    model_config = ConfigDict(frozen=True)

    track_id: str
    time: datetime
    lon: float
    lat: float
    sigma_m: float
    velocity_north_mps: float | None = None
    velocity_east_mps: float | None = None
    cog_deg: float | None = None
    sog_knots: float | None = None
    vessel_class: VesselClass = VesselClass.UNKNOWN
    length_m: float | None = None
    interp_method: InterpolationMethod
    gap_s: float | None = None
    flags: tuple[str, ...] = ()

    def to_local_xy(self, projector: LocalProjector) -> tuple[float, float]:
        return projector.to_local_xy(self.lon, self.lat)


def ais_observations_nearest_point(
    tracks: dict[str, pd.DataFrame],
    query_time: pd.Timestamp,
) -> list[AisObservation]:
    """One `AisObservation` per track, using the track's nearest-in-time
    *real* message as-is - no interpolation, no extrapolation, no motion
    model. This is what `FixedRadiusAssociator` (module C's Method 1, the
    "no motion model" baseline) is meant to be fed; contrast with
    `ais_observations_from_tracks` above, which motion-compensates via
    `interpolate_position` for Methods 2/3.

    `sigma_m` is always 0.0 here: this method does not model position
    uncertainty at all - the growth of true position error with time since
    the last real fix is exactly what Methods 2/3 correct for by not using
    this converter. `interp_method` is always `EXACT` for the same reason:
    the position returned *is* a real message's position, never a derived
    one. `gap_s` is the real `|dt|` to that message - this is what
    `FixedRadiusConfig.max_time_offset_s` gates on."""
    observations = []
    for track_id, track in tracks.items():
        if track.empty:
            continue
        nearest_idx = (track["timestamp"] - query_time).abs().idxmin()
        row = track.loc[nearest_idx]
        gap_s = abs((row["timestamp"] - query_time).total_seconds())

        observations.append(
            AisObservation(
                track_id=track_id,
                time=row["timestamp"],
                lon=row["lon"],
                lat=row["lat"],
                sigma_m=0.0,
                cog_deg=row.get("cog_deg"),
                sog_knots=row.get("sog_knots"),
                interp_method=InterpolationMethod.EXACT,
                gap_s=gap_s,
            )
        )
    return observations


def sar_observations_from_detections(
    detections: pd.DataFrame,
    *,
    env_by_scene: dict[str, dict[str, float]] | None = None,
) -> list[SarObservation]:
    """`scripts/detect_scene.py`'s (or `scripts/make_oracle_detections.py`'s)
    detections file -> `list[SarObservation]`. `env_by_scene` optionally
    supplies per-scene environmental context (wind_speed, wind_dir,
    distance_to_shore_km) — the detections file itself does not carry these
    today, so they are None unless a caller provides them."""
    env_by_scene = env_by_scene or {}
    observations = []
    for row in detections.itertuples():
        env = env_by_scene.get(row.scene_id, {})
        sigma_m = row.pos_uncertainty_m
        est_length_m = row.est_length_m
        observations.append(
            SarObservation(
                det_id=row.det_id,
                scene_id=row.scene_id,
                lon=row.lon,
                lat=row.lat,
                time=row.acquisition_time if pd.notna(row.acquisition_time) else None,
                score=row.score,
                sigma_m=sigma_m if pd.notna(sigma_m) else 0.0,
                est_length_m=est_length_m if pd.notna(est_length_m) else None,
                wind_speed=env.get("wind_speed"),
                wind_dir=env.get("wind_dir"),
                distance_to_shore_km=env.get("distance_to_shore_km"),
            )
        )
    return observations


def ais_observations_from_tracks(
    tracks: dict[str, pd.DataFrame],
    query_time: pd.Timestamp,
) -> list[AisObservation]:
    """One `AisObservation` per track, aligned to `query_time` via
    `marlin.ais.interpolate.interpolate_position`. Tracks with no messages
    are skipped. `vessel_class`/`length_m` are always UNKNOWN/None here:
    the current `AISMessage` schema carries no static vessel data (ship
    type, length) — only dynamic position reports."""
    observations = []
    for track_id, track in tracks.items():
        if track.empty:
            continue
        position = interpolate_position(track, query_time)

        velocity_north = velocity_east = None
        if len(track) >= 2:
            p0, p1 = track.iloc[-2], track.iloc[-1]
            dt_s = (p1["timestamp"] - p0["timestamp"]).total_seconds()
            if dt_s > 0:
                velocity_north, velocity_east = velocity_vector_mps(
                    p0["lat"], p0["lon"], p1["lat"], p1["lon"], dt_s
                )

        nearest_idx = (track["timestamp"] - query_time).abs().idxmin()
        nearest_row = track.loc[nearest_idx]
        gap_s = abs((nearest_row["timestamp"] - query_time).total_seconds())

        observations.append(
            AisObservation(
                track_id=track_id,
                time=position.timestamp,
                lon=position.lon,
                lat=position.lat,
                sigma_m=position.uncertainty_m,
                velocity_north_mps=velocity_north,
                velocity_east_mps=velocity_east,
                cog_deg=nearest_row.get("cog_deg"),
                sog_knots=nearest_row.get("sog_knots"),
                interp_method=position.method,
                gap_s=gap_s,
            )
        )
    return observations
