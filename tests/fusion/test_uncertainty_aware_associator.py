from datetime import UTC, datetime

import pytest

from marlin.ais.schemas import InterpolationMethod
from marlin.data.observations import AisObservation, SarObservation, VesselClass
from marlin.fusion.schemas import UncertaintyAwareConfig, UnmatchedReason
from marlin.fusion.uncertainty_aware_associator import UncertaintyAwareAssociator

TIME = datetime(2024, 1, 1, tzinfo=UTC)


def _sar(det_id, lon, lat, sigma_m=10.0, score=0.9, **kwargs):
    return SarObservation(
        det_id=det_id,
        scene_id="s1",
        lon=lon,
        lat=lat,
        time=TIME,
        score=score,
        sigma_m=sigma_m,
        **kwargs,
    )


def _ais(track_id, lon, lat, sigma_m=10.0, gap_s=0.0, **kwargs):
    return AisObservation(
        track_id=track_id,
        time=TIME,
        lon=lon,
        lat=lat,
        sigma_m=sigma_m,
        interp_method=InterpolationMethod.LINEAR,
        gap_s=gap_s,
        **kwargs,
    )


def test_hungarian_solution_is_one_to_one():
    sar = [_sar("d1", 10.0, 20.0), _sar("d2", 10.0001, 20.0)]
    ais = [_ais("t1", 10.0, 20.0), _ais("t2", 10.0001, 20.0)]

    output = UncertaintyAwareAssociator().associate(sar, ais)

    matched_dets = [m.det_id for m in output.matches]
    matched_tracks = [m.track_id for m in output.matches]
    assert len(matched_dets) == len(set(matched_dets))
    assert len(matched_tracks) == len(set(matched_tracks))


def test_adversarial_2x2_global_assignment_beats_independent_nn():
    # Detection A is closest to track2, but detection B is even closer to
    # track2 than A is to track1 - an independent-nearest-neighbour method
    # would have both chase track2 (and contend), while the global optimum
    # pairs A<->track1, B<->track2, which is a strictly better total cost.
    sar = [_sar("A", 10.0000, 20.0000), _sar("B", 10.0050, 20.0000)]
    ais = [_ais("track1", 10.0002, 20.0000), _ais("track2", 10.0049, 20.0000)]

    output = UncertaintyAwareAssociator().associate(sar, ais)

    by_det = {m.det_id: m.track_id for m in output.matches}
    assert by_det["A"] == "track1"
    assert by_det["B"] == "track2"


def test_larger_uncertainty_widens_effective_match_region():
    # a detection ~2km from a candidate: with tight (small) sigma this is
    # many sigma away and should cost far more / fail to match under a
    # tight gate, but with large sigma the same physical distance is only
    # a fraction of a sigma, so Mahalanobis cost should be much lower.
    sar_tight = _sar("d1", 10.02, 20.0, sigma_m=5.0)
    sar_wide = _sar("d1", 10.02, 20.0, sigma_m=2000.0)
    ais = [_ais("t1", 10.0, 20.0, sigma_m=5.0)]

    tight_output = UncertaintyAwareAssociator().associate([sar_tight], ais)
    wide_output = UncertaintyAwareAssociator().associate([sar_wide], ais)

    tight_cost = tight_output.cost_matrix[0, 0]
    wide_cost = wide_output.cost_matrix[0, 0]
    assert wide_cost < tight_cost


def test_missing_class_info_is_neutral_not_penalized():
    # both sides UNKNOWN (no length/type info) vs both sides matching SMALL
    # class should not make the unknown pair cost *more* due to class - it
    # should simply drop the class term from the weighted average.
    sar_unknown = _sar("d1", 10.0, 20.0, est_length_m=None)
    sar_known_small = _sar("d1", 10.0, 20.0, est_length_m=10.0)
    ais_unknown = _ais("t1", 10.0, 20.0, vessel_class=VesselClass.UNKNOWN)
    ais_known_small = _ais("t1", 10.0, 20.0, vessel_class=VesselClass.SMALL)

    unknown_output = UncertaintyAwareAssociator().associate([sar_unknown], [ais_unknown])
    matching_output = UncertaintyAwareAssociator().associate([sar_known_small], [ais_known_small])

    # identical geometry/time either way; the only difference is whether
    # the class term is included (matching, compatibility=1.0, C_ij=0) or
    # dropped (unknown) - both should be low-cost, neither penalized.
    assert unknown_output.cost_matrix[0, 0] == pytest.approx(
        matching_output.cost_matrix[0, 0], abs=1e-6
    )


def test_mismatched_class_increases_cost_over_unknown():
    sar_unknown = _sar("d1", 10.0, 20.0, est_length_m=None)
    sar_large = _sar("d1", 10.0, 20.0, est_length_m=150.0)
    ais_unknown = _ais("t1", 10.0, 20.0, vessel_class=VesselClass.UNKNOWN)
    ais_small = _ais("t1", 10.0, 20.0, vessel_class=VesselClass.SMALL)

    unknown_output = UncertaintyAwareAssociator().associate([sar_unknown], [ais_unknown])
    mismatched_output = UncertaintyAwareAssociator().associate([sar_large], [ais_small])

    assert mismatched_output.cost_matrix[0, 0] > unknown_output.cost_matrix[0, 0]


def test_dummy_assignment_yields_unmatched_when_cost_exceeds_threshold():
    sar = [_sar("d1", 10.0, 20.0, sigma_m=1.0)]
    ais = [_ais("t1", 10.05, 20.0, sigma_m=1.0)]  # ~5.5km away, tiny sigma -> huge Mahalanobis cost
    config = UncertaintyAwareConfig(max_gate_m=10_000.0, unmatched_cost_threshold=6.0)

    output = UncertaintyAwareAssociator(config).associate(sar, ais)

    assert output.matches == []
    assert len(output.unmatched_detections) == 1
    assert output.unmatched_tracks == ["t1"]


def test_use_uncertainty_false_falls_back_to_plain_distance():
    sar = [_sar("d1", 10.0, 20.0, sigma_m=1.0)]
    ais = [_ais("t1", 10.001, 20.0, sigma_m=1.0)]
    config = UncertaintyAwareConfig(use_uncertainty=False, fixed_distance_scale_m=500.0)

    output = UncertaintyAwareAssociator(config).associate(sar, ais)

    assert output.matches  # should still find a reasonable match
    assert output.matches[0].track_id == "t1"


def test_no_ais_available_when_nothing_within_search_radius():
    sar = [_sar("d1", 0.0, 0.0)]
    ais = [_ais("t1", 50.0, 50.0)]  # thousands of km away

    output = UncertaintyAwareAssociator().associate(sar, ais)

    assert output.unmatched_detections[0].reason == UnmatchedReason.NO_AIS_AVAILABLE


def test_empty_inputs_return_empty_output():
    output = UncertaintyAwareAssociator().associate([], [])
    assert output.matches == []
    assert output.unmatched_detections == []
    assert output.unmatched_tracks == []
