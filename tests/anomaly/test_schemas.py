from marlin.anomaly.schemas import (
    LoiteringConfig,
    RouteDeviationConfig,
    SpeedAnomalyConfig,
    TransmissionGapConfig,
    UnmatchedScoringConfig,
)


def test_unmatched_scoring_config_defaults_are_ordered_by_reason():
    config = UnmatchedScoringConfig()
    assert config.base_score_association_failure > config.base_score_no_ais_available
    assert config.base_score_uncertain > config.base_score_no_ais_available
    assert config.base_score_no_ais_available > config.base_score_non_vessel


def test_loitering_config_has_fallback_for_small_class_groups():
    config = LoiteringConfig()
    assert config.min_tracks_for_isolation_forest > 0
    assert config.fallback_zscore_threshold > 0


def test_route_deviation_config_weights_sum_to_one():
    config = RouteDeviationConfig()
    assert config.w_dead_reckoning + config.w_dbscan_noise == 1.0


def test_speed_anomaly_config_weights_sum_to_one():
    config = SpeedAnomalyConfig()
    assert config.w_zscore + config.w_lof == 1.0


def test_transmission_gap_config_has_fallback_threshold():
    config = TransmissionGapConfig()
    assert config.fallback_gap_threshold_s > 0
    assert config.min_gaps_for_self_baseline > 0
