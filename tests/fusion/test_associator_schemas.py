import numpy as np
import pytest
from pydantic import ValidationError

from marlin.fusion.schemas import (
    AssociationOutput,
    FixedRadiusConfig,
    MatchRecord,
    SpatioTemporalConfig,
    UncertaintyAwareConfig,
    UnmatchedDetectionRecord,
    UnmatchedReason,
)


def test_match_record_is_frozen_and_validates():
    match = MatchRecord(
        det_id="d1", track_id="t1", cost=1.5, confidence=0.8, margin=0.3, ambiguous=False
    )
    with pytest.raises(ValidationError):
        match.confidence = 0.1  # frozen


def test_unmatched_detection_record_reuses_shared_enum():
    record = UnmatchedDetectionRecord(
        det_id="d2", reason=UnmatchedReason.NO_AIS_AVAILABLE, evidence="no candidate within 50km"
    )
    assert record.reason == UnmatchedReason.NO_AIS_AVAILABLE


def test_association_output_holds_cost_matrix_and_labels():
    output = AssociationOutput(
        matches=[],
        unmatched_detections=[],
        unmatched_tracks=["t1"],
        cost_matrix=np.zeros((2, 1)),
        det_ids=["d1", "d2"],
        track_ids=["t1"],
    )
    assert output.cost_matrix.shape == (2, 1)
    assert output.unmatched_tracks == ["t1"]


def test_fixed_radius_config_defaults_and_literal():
    config = FixedRadiusConfig()
    assert config.assignment == "independent_nn"
    with pytest.raises(ValidationError):
        FixedRadiusConfig(assignment="bogus")


def test_spatiotemporal_config_spatial_only_toggle():
    config = SpatioTemporalConfig(spatial_only=True)
    assert config.spatial_only is True


def test_uncertainty_aware_config_weight_defaults_sum_near_one():
    config = UncertaintyAwareConfig()
    total = config.w_distance + config.w_time + config.w_velocity + config.w_class
    assert total == pytest.approx(1.0)
