from datetime import UTC, datetime

from marlin.ais.schemas import InterpolationMethod
from marlin.data.observations import AisObservation, SarObservation
from marlin.fusion.fixed_radius_associator import FixedRadiusAssociator
from marlin.fusion.schemas import FixedRadiusConfig, UnmatchedReason

TIME = datetime(2024, 1, 1, tzinfo=UTC)


def _sar(det_id, lon, lat):
    return SarObservation(
        det_id=det_id, scene_id="s1", lon=lon, lat=lat, time=TIME, score=0.9, sigma_m=10.0
    )


def _ais(track_id, lon, lat, gap_s=0.0):
    return AisObservation(
        track_id=track_id,
        time=TIME,
        lon=lon,
        lat=lat,
        sigma_m=0.0,
        interp_method=InterpolationMethod.EXACT,
        gap_s=gap_s,
    )


def test_coincident_detection_matches_within_gate():
    sar = [_sar("d1", 10.0, 20.0)]
    ais = [_ais("t1", 10.0, 20.0)]

    output = FixedRadiusAssociator().associate(sar, ais)

    assert len(output.matches) == 1
    assert output.matches[0].det_id == "d1"
    assert output.matches[0].track_id == "t1"
    assert output.unmatched_detections == []


def test_time_offset_beyond_threshold_is_unmatched():
    sar = [_sar("d1", 10.0, 20.0)]
    ais = [_ais("t1", 10.0, 20.0, gap_s=120.0)]
    config = FixedRadiusConfig(max_time_offset_s=60.0)

    output = FixedRadiusAssociator(config).associate(sar, ais)

    assert output.matches == []
    assert output.unmatched_detections[0].reason == UnmatchedReason.NO_AIS_AVAILABLE


def test_distance_beyond_gate_is_association_failure():
    sar = [_sar("d1", 10.0, 20.0)]
    ais = [_ais("t1", 10.05, 20.0)]  # ~5.5km away
    config = FixedRadiusConfig(max_distance_m=1000.0, max_time_offset_s=60.0)

    output = FixedRadiusAssociator(config).associate(sar, ais)

    assert output.matches == []
    assert output.unmatched_detections[0].reason == UnmatchedReason.ASSOCIATION_FAILURE


def test_independent_nn_allows_many_to_one():
    sar = [_sar("d1", 10.0, 20.0), _sar("d2", 10.0001, 20.0)]
    ais = [_ais("t1", 10.0, 20.0)]
    config = FixedRadiusConfig(assignment="independent_nn", max_distance_m=1000.0)

    output = FixedRadiusAssociator(config).associate(sar, ais)

    assert len(output.matches) == 2
    assert {m.track_id for m in output.matches} == {"t1"}


def test_greedy_one_to_one_leaves_the_loser_unmatched():
    sar = [_sar("d1", 10.0, 20.0), _sar("d2", 10.0001, 20.0)]
    ais = [_ais("t1", 10.0, 20.0)]
    config = FixedRadiusConfig(assignment="greedy_one_to_one", max_distance_m=1000.0)

    output = FixedRadiusAssociator(config).associate(sar, ais)

    assert len(output.matches) == 1
    assert output.matches[0].det_id == "d1"  # the closer one wins
    assert len(output.unmatched_detections) == 1


def test_no_candidates_gives_no_ais_available():
    sar = [_sar("d1", 10.0, 20.0)]
    output = FixedRadiusAssociator().associate(sar, [])
    assert output.unmatched_detections[0].reason == UnmatchedReason.NO_AIS_AVAILABLE
