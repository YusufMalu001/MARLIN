from datetime import datetime

import pandas as pd
import pytest
from pydantic import ValidationError

from marlin.ais.schemas import InterpolationMethod
from marlin.ais.synthetic import generate_synthetic_track
from marlin.data.observations import (
    AisObservation,
    LocalProjector,
    SarObservation,
    VesselClass,
    ais_observations_from_tracks,
    ais_observations_nearest_point,
    class_compatibility,
    classify_length,
    sar_observations_from_detections,
)


@pytest.mark.parametrize(
    "lon,lat",
    [(4.06, 6.55), (-73.9, 40.7), (139.7, 35.7), (0.0, 0.0)],
)
def test_local_projector_round_trip_under_one_metre(lon, lat):
    projector = LocalProjector(center_lon=lon, center_lat=lat)
    # offset point, not the center itself, to actually exercise the projection
    test_lon, test_lat = lon + 0.05, lat + 0.03
    x, y = projector.to_local_xy(test_lon, test_lat)
    round_tripped_lon, round_tripped_lat = projector.to_lonlat(x, y)

    # ~1e-5 degrees is well under 1 metre at any latitude
    assert abs(round_tripped_lon - test_lon) < 1e-5
    assert abs(round_tripped_lat - test_lat) < 1e-5


def test_sar_observations_from_detections_builds_expected_fields():
    detections = pd.DataFrame(
        [
            {
                "det_id": "s1_0",
                "scene_id": "s1",
                "lon": 4.0,
                "lat": 6.5,
                "score": 0.9,
                "bbox_px": None,
                "acquisition_time": None,
                "est_length_m": float("nan"),
                "pos_uncertainty_m": float("nan"),
            }
        ]
    )
    observations = sar_observations_from_detections(detections)
    assert len(observations) == 1
    obs = observations[0]
    assert obs.det_id == "s1_0"
    assert obs.time is None
    assert obs.est_length_m is None
    assert obs.sigma_m == 0.0


def test_sar_observations_from_detections_uses_env_context_when_given():
    detections = pd.DataFrame(
        [
            {
                "det_id": "s1_0",
                "scene_id": "s1",
                "lon": 4.0,
                "lat": 6.5,
                "score": 0.9,
                "bbox_px": None,
                "acquisition_time": None,
                "est_length_m": None,
                "pos_uncertainty_m": 10.0,
            }
        ]
    )
    observations = sar_observations_from_detections(
        detections, env_by_scene={"s1": {"wind_speed": 5.0, "distance_to_shore_km": 2.0}}
    )
    assert observations[0].wind_speed == 5.0
    assert observations[0].distance_to_shore_km == 2.0


def test_ais_observations_from_tracks_aligns_to_query_time():
    track = generate_synthetic_track(
        "999", datetime(2024, 1, 1, 0, 0, 0), n_points=10, interval_s=60.0
    )
    observations = ais_observations_from_tracks(
        {"999": track}, pd.Timestamp(datetime(2024, 1, 1, 0, 2, 30))
    )
    assert len(observations) == 1
    obs = observations[0]
    assert obs.track_id == "999"
    assert obs.velocity_north_mps is not None
    assert obs.gap_s == pytest.approx(30.0)


def test_ais_observations_from_tracks_skips_empty_tracks():
    observations = ais_observations_from_tracks(
        {"empty": pd.DataFrame(columns=["mmsi", "timestamp", "lat", "lon"])},
        pd.Timestamp(datetime(2024, 1, 1)),
    )
    assert observations == []


def test_ais_observations_nearest_point_uses_real_fix_not_interpolated():
    track = generate_synthetic_track(
        "999", datetime(2024, 1, 1, 0, 0, 0), n_points=10, interval_s=60.0
    )
    query_time = pd.Timestamp(datetime(2024, 1, 1, 0, 2, 30))

    observations = ais_observations_nearest_point({"999": track}, query_time)

    assert len(observations) == 1
    obs = observations[0]
    assert obs.track_id == "999"
    assert obs.interp_method == InterpolationMethod.EXACT
    assert obs.sigma_m == 0.0
    assert obs.gap_s == pytest.approx(30.0)
    # the nearest real message is exactly at an on-grid timestamp, never the
    # interpolated midpoint lon/lat a motion-compensated converter would give
    nearest_row = track.loc[(track["timestamp"] - query_time).abs().idxmin()]
    assert obs.lon == pytest.approx(nearest_row["lon"])
    assert obs.lat == pytest.approx(nearest_row["lat"])
    assert obs.time == nearest_row["timestamp"]


def test_ais_observations_nearest_point_skips_empty_tracks():
    observations = ais_observations_nearest_point(
        {"empty": pd.DataFrame(columns=["mmsi", "timestamp", "lat", "lon"])},
        pd.Timestamp(datetime(2024, 1, 1)),
    )
    assert observations == []


def test_sar_observation_schema_requires_core_fields():
    with pytest.raises(ValidationError):
        SarObservation(det_id="x")  # missing scene_id/lon/lat/time/score/sigma_m


def test_ais_observation_schema_optional_fields_default():
    obs = AisObservation(
        track_id="1",
        time=datetime(2024, 1, 1),
        lon=0.0,
        lat=0.0,
        sigma_m=0.0,
        interp_method="exact",
    )
    assert obs.vessel_class is VesselClass.UNKNOWN
    assert obs.flags == ()


@pytest.mark.parametrize(
    "length_m,expected",
    [(5.0, VesselClass.SMALL), (50.0, VesselClass.MEDIUM), (200.0, VesselClass.LARGE)],
)
def test_classify_length_buckets(length_m, expected):
    assert classify_length(length_m) == expected


def test_classify_length_none_and_nan_are_unknown():
    assert classify_length(None) is VesselClass.UNKNOWN
    assert classify_length(float("nan")) is VesselClass.UNKNOWN


def test_class_compatibility_same_class_is_one():
    assert class_compatibility(VesselClass.SMALL, VesselClass.SMALL) == 1.0


def test_class_compatibility_adjacent_classes_is_half():
    assert class_compatibility(VesselClass.SMALL, VesselClass.MEDIUM) == 0.5


def test_class_compatibility_far_classes_is_zero():
    assert class_compatibility(VesselClass.SMALL, VesselClass.LARGE) == 0.0


def test_class_compatibility_missing_is_none_not_zero():
    # Missing information must be distinguishable from a known incompatibility.
    assert class_compatibility(VesselClass.SMALL, VesselClass.UNKNOWN) is None
    assert class_compatibility(VesselClass.UNKNOWN, VesselClass.UNKNOWN) is None
