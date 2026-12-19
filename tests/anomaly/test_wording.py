import pytest

from marlin.anomaly.schemas import AnomalyRecord, AnomalyType
from marlin.anomaly.wording import FORBIDDEN_PHRASES, find_forbidden_phrases


def _record(evidence: list[str]) -> AnomalyRecord:
    return AnomalyRecord(
        anomaly_type=AnomalyType.LOITERING,
        scene_id="scene1",
        track_id="t1",
        score=0.5,
        confidence=0.5,
        review_recommended=False,
        evidence=evidence,
        contributing_features={},
    )


def test_find_forbidden_phrases_empty_for_clean_text():
    assert find_forbidden_phrases("dwell time 3600s within 500m radius") == []


def test_find_forbidden_phrases_is_case_insensitive():
    assert find_forbidden_phrases("This Vessel Is SUSPICIOUS VESSEL") == ["suspicious vessel"]


@pytest.mark.parametrize("phrase", FORBIDDEN_PHRASES)
def test_anomaly_record_rejects_every_forbidden_phrase(phrase):
    with pytest.raises(ValueError, match="forbidden wording"):
        _record([f"this vessel shows {phrase} behavior"])


def test_anomaly_record_accepts_clean_evidence():
    record = _record(["dwell time 7200s within 500m radius, 0.9 low-speed fraction"])
    assert record.evidence == ["dwell time 7200s within 500m radius, 0.9 low-speed fraction"]


def test_anomaly_record_review_recommended_never_implies_verdict_in_evidence():
    # A record review_recommended=True must still carry wording-policy-clean
    # evidence - "review_recommended" itself is a flag, not text, so this
    # just confirms the validator still runs when the flag is True.
    with pytest.raises(ValueError):
        AnomalyRecord(
            anomaly_type=AnomalyType.AIS_UNMATCHED,
            scene_id="scene1",
            det_id="d1",
            score=0.9,
            confidence=0.9,
            review_recommended=True,
            evidence=["dark vessel detected"],
            contributing_features={},
        )
