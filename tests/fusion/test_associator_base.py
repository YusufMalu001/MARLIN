from datetime import UTC, datetime

from marlin.ais.schemas import InterpolationMethod
from marlin.data.observations import AisObservation, SarObservation
from marlin.fusion.associator_base import project_observations


def _sar(lon, lat, det_id="d1"):
    return SarObservation(
        det_id=det_id, scene_id="s1", lon=lon, lat=lat, time=None, score=0.9, sigma_m=10.0
    )


def _ais(lon, lat, track_id="t1"):
    return AisObservation(
        track_id=track_id,
        time=datetime(2024, 1, 1, tzinfo=UTC),
        lon=lon,
        lat=lat,
        sigma_m=5.0,
        interp_method=InterpolationMethod.EXACT,
    )


def test_project_observations_round_trips_to_near_zero_at_centroid():
    sar = [_sar(10.0, 20.0)]
    ais = [_ais(10.0, 20.0)]

    sar_xy, ais_xy, projector = project_observations(sar, ais)

    assert len(sar_xy) == 1
    assert len(ais_xy) == 1
    # both points are identical and at the centroid of the whole set, so
    # their local-xy projection should land at (0, 0)
    assert abs(sar_xy[0][0]) < 1.0
    assert abs(sar_xy[0][1]) < 1.0
    assert sar_xy[0] == ais_xy[0]
    # sanity: the projector really is centred near there
    lon, lat = projector.to_lonlat(0.0, 0.0)
    assert abs(lon - 10.0) < 1e-6
    assert abs(lat - 20.0) < 1e-6


def test_project_observations_handles_empty_input():
    sar_xy, ais_xy, projector = project_observations([], [])
    assert sar_xy == []
    assert ais_xy == []
    assert projector is not None
