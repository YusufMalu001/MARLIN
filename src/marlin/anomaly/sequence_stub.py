"""TODO stub for later comparison: a sequence-model anomaly detector.

Not implemented. Left as a clean extension point, same pattern as
`marlin.fusion.jpda_associator.JPDAAssociator`: the five categories in this
module (`loitering`, `route_deviation`, `speed_anomaly`,
`transmission_gap`, `unmatched_scoring`) are all interpretable-first,
feature-engineered methods. A sequence model (e.g. an LSTM/transformer
autoencoder over raw per-track fix sequences) would learn its own notion of
"normal" directly from trajectories instead of from hand-built features -
worth comparing against once there is enough real AIS data to train one
without overfitting to this project's own synthetic scenarios.
"""

from __future__ import annotations

import pandas as pd

from marlin.anomaly.schemas import AnomalyRecord


class SequenceAnomalyDetector:
    """Stretch goal, not yet implemented."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "SequenceAnomalyDetector is a TODO stub for later comparison against "
            "the interpretable-first detectors in this module. Not yet implemented."
        )

    def score(self, tracks: dict[str, pd.DataFrame], scene_id: str) -> list[AnomalyRecord]:
        raise NotImplementedError
