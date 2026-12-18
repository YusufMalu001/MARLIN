from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from marlin.fusion.engine import associate_detections
from marlin.fusion.schemas import AssociationConfig, AssociationStatus, UnmatchedReason
from marlin.sar.schemas import SARDetection

SCENE_TIME = datetime(2024, 1, 1, tzinfo=UTC)


def _detection(row=0, col=0, lat=10.0, lon=20.0, score=1.0, scene_id="s1") -> SARDetection:
    return SARDetection(
        scene_id=scene_id,
        detect_scene_row=row,
        detect_scene_column=col,
        lon=lon,
        lat=lat,
        score=score,
    )


def _single_point_track(mmsi: str, lat: float, lon: float, timestamp=SCENE_TIME) -> pd.DataFrame:
    return pd.DataFrame(
        [{"mmsi": mmsi, "timestamp": pd.Timestamp(timestamp), "lat": lat, "lon": lon}]
    )


def test_single_detection_matches_coincident_track():
    detection = _detection(lat=10.0, lon=20.0)
    tracks = {"111": _single_point_track("111", 10.0, 20.0)}

    results = associate_detections([detection], tracks, SCENE_TIME)

    assert len(results) == 1
    assert results[0].status == AssociationStatus.MATCHED
    assert results[0].matched_mmsi == "111"
    assert results[0].distance_m == pytest.approx(0.0, abs=1.0)
    assert results[0].unmatched_reason is None


def test_no_tracks_gives_no_ais_available():
    detection = _detection()
    results = associate_detections([detection], {}, SCENE_TIME)

    assert results[0].status == AssociationStatus.UNMATCHED
    assert results[0].unmatched_reason == UnmatchedReason.NO_AIS_AVAILABLE
    assert results[0].matched_mmsi is None


def test_track_far_beyond_search_radius_gives_no_ais_available():
    detection = _detection(lat=0.0, lon=0.0)
    far_track = {"111": _single_point_track("111", lat=50.0, lon=50.0)}  # thousands of km away

    results = associate_detections([detection], far_track, SCENE_TIME)

    assert results[0].unmatched_reason == UnmatchedReason.NO_AIS_AVAILABLE


def test_track_outside_gate_but_within_search_radius_gives_association_failure():
    detection = _detection(lat=10.0, lon=20.0)
    # ~5.5km away: outside a 1km gate, but well inside the 50km no-AIS search radius
    nearby_but_outside_gate = {"111": _single_point_track("111", lat=10.05, lon=20.0)}

    results = associate_detections([detection], nearby_but_outside_gate, SCENE_TIME)

    assert results[0].unmatched_reason == UnmatchedReason.ASSOCIATION_FAILURE


def test_uncertainty_widens_the_gate():
    # a single-point track, queried 2h after its only message: extrapolation
    # with no velocity information assumes a ~10 m/s drift budget, giving a
    # large uncertainty_m that should let a ~5km-distant detection match
    # under a generous config but not under a tight (multiplier=0) one.
    detection = _detection(lat=10.045, lon=20.0)  # ~5km north of the track's anchor
    old_time = pd.Timestamp(SCENE_TIME) - timedelta(hours=2)
    track = {"111": _single_point_track("111", 10.0, 20.0, timestamp=old_time)}

    tight_config = AssociationConfig(max_gate_distance_m=1000.0, uncertainty_multiplier=0.0)
    wide_config = AssociationConfig(max_gate_distance_m=1000.0, uncertainty_multiplier=2.0)

    tight_result = associate_detections([detection], track, SCENE_TIME, tight_config)[0]
    wide_result = associate_detections([detection], track, SCENE_TIME, wide_config)[0]

    assert tight_result.status == AssociationStatus.UNMATCHED
    assert wide_result.status == AssociationStatus.MATCHED


def test_two_detections_compete_for_one_track_only_one_matches():
    near_detection = _detection(row=0, lat=10.0, lon=20.0001)
    far_detection = _detection(row=1, lat=10.0, lon=20.0002)
    track = {"111": _single_point_track("111", 10.0, 20.0)}

    results = associate_detections([near_detection, far_detection], track, SCENE_TIME)

    statuses = [r.status for r in results]
    assert statuses.count(AssociationStatus.MATCHED) == 1
    matched = next(r for r in results if r.status == AssociationStatus.MATCHED)
    unmatched = next(r for r in results if r.status == AssociationStatus.UNMATCHED)
    assert matched.detect_scene_row == 0  # the nearer one wins
    assert unmatched.unmatched_reason == UnmatchedReason.UNCERTAIN  # lost contention, not absent


def test_global_assignment_minimizes_total_distance_not_greedy():
    # detection A is very close to track 2, slightly closer to track 1 than
    # detection B is; a naive greedy-by-row algorithm could grab the wrong
    # pairing. The optimal assignment should pair each detection with the
    # track that minimizes total distance.
    detection_a = _detection(row=0, lat=10.0000, lon=20.0000)
    detection_b = _detection(row=1, lat=10.0100, lon=20.0000)
    tracks = {
        "track1": _single_point_track("track1", 10.0001, 20.0000),  # very close to A
        "track2": _single_point_track("track2", 10.0099, 20.0000),  # very close to B
    }

    results = associate_detections([detection_a, detection_b], tracks, SCENE_TIME)

    by_row = {r.detect_scene_row: r for r in results}
    assert by_row[0].matched_mmsi == "track1"
    assert by_row[1].matched_mmsi == "track2"
    assert all(r.status == AssociationStatus.MATCHED for r in results)


def test_empty_detections_returns_empty_list():
    assert associate_detections([], {"111": _single_point_track("111", 0.0, 0.0)}, SCENE_TIME) == []


def test_unmatched_reason_is_none_when_matched():
    detection = _detection(lat=10.0, lon=20.0)
    track = {"111": _single_point_track("111", 10.0, 20.0)}
    results = associate_detections([detection], track, SCENE_TIME)
    assert results[0].unmatched_reason is None
