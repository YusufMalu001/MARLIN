from datetime import UTC, datetime

from marlin.pipeline.schemas import RunSummary


def _summary(**overrides) -> RunSummary:
    fields = {
        "run_id": "run_a",
        "scene_id": "scene_a",
        "mode": "demo",
        "n_detections": 10,
        "n_tracks": 8,
        "n_matched": 6,
        "n_unmatched": 4,
        "n_ambiguous": 1,
        "n_anomalies_by_category": {"loitering": 2, "speed_anomaly": 1},
        "generated_at": datetime(2026, 1, 1, tzinfo=UTC),
    }
    fields.update(overrides)
    return RunSummary(**fields)


def test_run_summary_round_trips_through_json():
    summary = _summary()
    restored = RunSummary.model_validate_json(summary.model_dump_json())
    assert restored == summary


def test_run_summary_is_frozen():
    summary = _summary()
    try:
        summary.n_detections = 99
        raised = False
    except Exception:
        raised = True
    assert raised


def test_run_summary_matched_plus_unmatched_can_equal_detections():
    summary = _summary(n_detections=10, n_matched=6, n_unmatched=4)
    assert summary.n_matched + summary.n_unmatched == summary.n_detections
