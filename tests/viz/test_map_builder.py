from datetime import UTC, datetime

import pandas as pd

from marlin.ais.schemas import InterpolationMethod
from marlin.anomaly.schemas import AnomalyRecord, AnomalyType
from marlin.data.observations import AisObservation, SarObservation, VesselClass
from marlin.fusion.schemas import MatchRecord, UnmatchedDetectionRecord, UnmatchedReason
from marlin.viz.map_builder import REVIEW_PRIORITY_LABEL, build_map


def _sar(det_id: str, lon: float, lat: float) -> SarObservation:
    return SarObservation(
        det_id=det_id,
        scene_id="scene_a",
        lon=lon,
        lat=lat,
        time=datetime(2026, 1, 1, tzinfo=UTC),
        score=0.9,
        sigma_m=20.0,
    )


def _ais(track_id: str, lon: float, lat: float) -> AisObservation:
    return AisObservation(
        track_id=track_id,
        time=datetime(2026, 1, 1, tzinfo=UTC),
        lon=lon,
        lat=lat,
        sigma_m=50.0,
        vessel_class=VesselClass.UNKNOWN,
        interp_method=InterpolationMethod.LINEAR,
    )


def _track(lats: list[float], lons: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"lat": lats, "lon": lons})


def _anomaly(anomaly_type: AnomalyType, track_id: str, score: float) -> AnomalyRecord:
    return AnomalyRecord(
        anomaly_type=anomaly_type,
        scene_id="scene_a",
        track_id=track_id,
        det_id=None,
        time=datetime(2026, 1, 1, tzinfo=UTC),
        lon=1.01,
        lat=2.01,
        score=score,
        confidence=0.8,
        review_recommended=score > 0.5,
        evidence=["dwell_time_s=9000.0: well above class peers"],
        contributing_features={"dwell_time_s": 9000.0},
    )


def test_build_map_writes_html_with_expected_content(tmp_path):
    sar_obs = [_sar("det_0", 1.0, 2.0), _sar("det_1", 1.5, 2.5)]
    ais_obs = [_ais("track_0", 1.01, 2.01)]
    tracks = {"track_0": _track([2.0, 2.005, 2.01], [1.0, 1.005, 1.01])}
    matches = [
        MatchRecord(
            det_id="det_0",
            track_id="track_0",
            cost=0.1,
            confidence=0.95,
            margin=0.4,
            ambiguous=False,
        )
    ]
    unmatched = [
        UnmatchedDetectionRecord(
            det_id="det_1",
            reason=UnmatchedReason.NO_AIS_AVAILABLE,
            evidence="no AIS candidate within gate",
        )
    ]
    anomalies = [_anomaly(AnomalyType.LOITERING, "track_0", 0.9)]

    out_path = build_map(
        sar_obs, ais_obs, tracks, matches, unmatched, anomalies, tmp_path / "map.html"
    )

    assert out_path.exists()
    html = out_path.read_text()
    assert "<html" in html.lower()
    assert REVIEW_PRIORITY_LABEL in html
    assert "SAR detections" in html
    assert "AIS tracks" in html
    assert "Associations" in html
    assert "Anomaly: loitering" in html


def test_build_map_handles_no_anomalies_and_no_matches(tmp_path):
    sar_obs = [_sar("det_0", 1.0, 2.0)]
    ais_obs: list[AisObservation] = []
    tracks: dict[str, pd.DataFrame] = {}
    matches: list[MatchRecord] = []
    unmatched = [
        UnmatchedDetectionRecord(
            det_id="det_0", reason=UnmatchedReason.NO_AIS_AVAILABLE, evidence="no tracks at all"
        )
    ]

    out_path = build_map(sar_obs, ais_obs, tracks, matches, unmatched, [], tmp_path / "map.html")
    assert out_path.exists()
    assert out_path.stat().st_size > 1000
