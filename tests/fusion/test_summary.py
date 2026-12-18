from marlin.fusion.schemas import AssociationResult, AssociationStatus, UnmatchedReason
from marlin.fusion.summary import summarize_associations


def _result(status, mmsi=None, distance=None, uncertainty=None, reason=None) -> AssociationResult:
    return AssociationResult(
        scene_id="s1",
        detect_scene_row=0,
        detect_scene_column=0,
        detection_lon=0.0,
        detection_lat=0.0,
        status=status,
        matched_mmsi=mmsi,
        distance_m=distance,
        ais_uncertainty_m=uncertainty,
        unmatched_reason=reason,
    )


def test_summarize_empty():
    summary = summarize_associations([])
    assert summary["n_total"] == 0
    assert summary["match_rate"] == 0.0
    assert summary["mean_distance_m"] is None


def test_summarize_counts_and_rates():
    results = [
        _result(AssociationStatus.MATCHED, mmsi="a", distance=10.0, uncertainty=5.0),
        _result(AssociationStatus.MATCHED, mmsi="b", distance=20.0, uncertainty=15.0),
        _result(AssociationStatus.UNMATCHED, reason=UnmatchedReason.NO_AIS_AVAILABLE),
        _result(AssociationStatus.UNMATCHED, reason=UnmatchedReason.ASSOCIATION_FAILURE),
        _result(AssociationStatus.UNMATCHED, reason=UnmatchedReason.ASSOCIATION_FAILURE),
    ]

    summary = summarize_associations(results)

    assert summary["n_total"] == 5
    assert summary["n_matched"] == 2
    assert summary["n_unmatched"] == 3
    assert summary["match_rate"] == 0.4
    assert summary["unmatched_reason_counts"] == {"no_ais_available": 1, "association_failure": 2}
    assert summary["mean_distance_m"] == 15.0
    assert summary["mean_ais_uncertainty_m"] == 10.0
