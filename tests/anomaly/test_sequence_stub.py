import pytest

from marlin.anomaly.sequence_stub import SequenceAnomalyDetector


def test_sequence_anomaly_detector_is_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        SequenceAnomalyDetector()
