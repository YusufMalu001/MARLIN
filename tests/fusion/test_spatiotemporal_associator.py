from datetime import UTC, datetime

from marlin.ais.schemas import InterpolationMethod
from marlin.data.observations import AisObservation, SarObservation
from marlin.fusion.schemas import SpatioTemporalConfig, UnmatchedReason
from marlin.fusion.spatiotemporal_associator import SpatioTemporalAssociator

TIME = datetime(2024, 1, 1, tzinfo=UTC)


def _sar(det_id, lon, lat):
    return SarObservation(
        det_id=det_id, scene_id="s1", lon=lon, lat=lat, time=TIME, score=0.9, sigma_m=10.0
    )


def _ais(track_id, lon, lat, gap_s=0.0, velocity_north=None, velocity_east=None):
    return AisObservation(
        track_id=track_id,
        time=TIME,
        lon=lon,
        lat=lat,
        sigma_m=20.0,
        interp_method=InterpolationMethod.LINEAR,
        gap_s=gap_s,
        velocity_north_mps=velocity_north,
        velocity_east_mps=velocity_east,
    )


def test_coincident_match():
    sar = [_sar("d1", 10.0, 20.0)]
    ais = [_ais("t1", 10.0, 20.0)]

    output = SpatioTemporalAssociator().associate(sar, ais)

    assert len(output.matches) == 1
    assert output.matches[0].track_id == "t1"


def test_spatial_only_ignores_speed_and_rejects_far_fast_candidate():
    # ~5km away, but the candidate is fast and has a large gap - under full
    # spatiotemporal gating this should be within gate; under spatial-only
    # it should not be.
    sar = [_sar("d1", 10.045, 20.0)]
    ais = [_ais("t1", 10.0, 20.0, gap_s=600.0, velocity_north=10.0, velocity_east=0.0)]

    spatiotemporal = SpatioTemporalAssociator(
        SpatioTemporalConfig(base_gate_m=1000.0, speed_gate_factor=1.0, max_gate_m=20_000.0)
    )
    spatial_only = SpatioTemporalAssociator(
        SpatioTemporalConfig(base_gate_m=1000.0, spatial_only=True)
    )

    full_result = spatiotemporal.associate(sar, ais)
    spatial_result = spatial_only.associate(sar, ais)

    assert len(full_result.matches) == 1
    assert spatial_result.matches == []
    assert spatial_result.unmatched_detections[0].reason == UnmatchedReason.ASSOCIATION_FAILURE


def test_gate_capped_at_max_gate_m():
    sar = [_sar("d1", 11.0, 20.0)]  # very far away
    ais = [_ais("t1", 10.0, 20.0, gap_s=100_000.0, velocity_north=100.0, velocity_east=0.0)]
    config = SpatioTemporalConfig(base_gate_m=1000.0, max_gate_m=5000.0, max_time_offset_s=1e9)

    output = SpatioTemporalAssociator(config).associate(sar, ais)

    assert output.matches == []  # distance (~100km) far exceeds the capped 5km gate


def test_time_offset_beyond_threshold_gives_no_ais_available():
    sar = [_sar("d1", 10.0, 20.0)]
    ais = [_ais("t1", 10.0, 20.0, gap_s=10_000.0)]
    config = SpatioTemporalConfig(max_time_offset_s=600.0)

    output = SpatioTemporalAssociator(config).associate(sar, ais)

    assert output.matches == []
    assert output.unmatched_detections[0].reason == UnmatchedReason.NO_AIS_AVAILABLE


def test_no_candidates_gives_no_ais_available():
    sar = [_sar("d1", 10.0, 20.0)]
    output = SpatioTemporalAssociator().associate(sar, [])
    assert output.unmatched_detections[0].reason == UnmatchedReason.NO_AIS_AVAILABLE


def test_independent_nn_allows_many_to_one():
    sar = [_sar("d1", 10.0, 20.0), _sar("d2", 10.0001, 20.0)]
    ais = [_ais("t1", 10.0, 20.0)]

    output = SpatioTemporalAssociator().associate(sar, ais)

    assert len(output.matches) == 2
    assert {m.track_id for m in output.matches} == {"t1"}
