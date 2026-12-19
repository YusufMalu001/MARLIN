"""Builds one self-contained interactive HTML map for a pipeline run.

Layers (toggled via `folium.LayerControl`): SAR detections by association
status, AIS tracks with their predicted position + uncertainty, association
lines with confidence, and anomalies by category. Every anomaly popup
carries the literal label below - a review-priority score is never a
finding of wrongdoing (see CLAUDE.md's terminology rule).
"""

from __future__ import annotations

from pathlib import Path

import folium
import pandas as pd

from marlin.anomaly.schemas import AnomalyRecord
from marlin.data.observations import AisObservation, SarObservation
from marlin.fusion.schemas import MatchRecord, UnmatchedDetectionRecord

REVIEW_PRIORITY_LABEL = "review priority, not a finding of wrongdoing"

_STATUS_COLOR = {"matched": "green", "unmatched": "orange", "ambiguous": "beige"}

_ANOMALY_COLOR = {
    "ais_unmatched": "orange",
    "loitering": "purple",
    "route_deviation": "darkred",
    "speed_anomaly": "red",
    "transmission_gap": "cadetblue",
}


def _map_center(
    sar_obs: list[SarObservation], ais_obs: list[AisObservation]
) -> tuple[float, float]:
    lats = [o.lat for o in sar_obs] + [o.lat for o in ais_obs]
    lons = [o.lon for o in sar_obs] + [o.lon for o in ais_obs]
    if not lats:
        return 0.0, 0.0
    return sum(lats) / len(lats), sum(lons) / len(lons)


def _add_detection_layers(
    m: folium.Map,
    sar_obs: list[SarObservation],
    matches: list[MatchRecord],
    unmatched: list[UnmatchedDetectionRecord],
) -> dict[str, str]:
    """Adds the SAR-detection layer; returns `det_id -> status` for reuse by
    the association-line layer."""
    ambiguous_ids = {m_.det_id for m_ in matches if m_.ambiguous}
    matched_ids = {m_.det_id for m_ in matches if not m_.ambiguous}
    unmatched_ids = {u.det_id for u in unmatched}

    status_by_det_id: dict[str, str] = {}
    layer = folium.FeatureGroup(name="SAR detections", show=True)
    for obs in sar_obs:
        if obs.det_id in ambiguous_ids:
            status = "ambiguous"
        elif obs.det_id in matched_ids:
            status = "matched"
        elif obs.det_id in unmatched_ids:
            status = "unmatched"
        else:
            status = "unmatched"
        status_by_det_id[obs.det_id] = status
        folium.CircleMarker(
            location=(obs.lat, obs.lon),
            radius=5,
            color=_STATUS_COLOR[status],
            fill=True,
            fill_opacity=0.8,
            popup=folium.Popup(
                f"det_id: {obs.det_id}<br>status: {status}<br>score: {obs.score:.2f}"
                f"<br>est_length_m: {obs.est_length_m}",
                max_width=250,
            ),
        ).add_to(layer)
    layer.add_to(m)
    return status_by_det_id


def _add_track_layers(
    m: folium.Map, tracks: dict[str, pd.DataFrame], ais_obs: list[AisObservation]
) -> dict[str, tuple[float, float]]:
    """Adds the AIS-track layer (real fixes as a polyline, predicted
    position + uncertainty circle as a marker); returns `track_id ->
    predicted (lat, lon)` for reuse by the association-line layer."""
    layer = folium.FeatureGroup(name="AIS tracks", show=True)
    for track in tracks.values():
        points = list(zip(track["lat"], track["lon"], strict=True))
        if len(points) >= 2:
            folium.PolyLine(points, color="blue", weight=2, opacity=0.6).add_to(layer)

    predicted_by_track_id: dict[str, tuple[float, float]] = {}
    for obs in ais_obs:
        predicted_by_track_id[obs.track_id] = (obs.lat, obs.lon)
        folium.CircleMarker(
            location=(obs.lat, obs.lon),
            radius=4,
            color="blue",
            fill=True,
            fill_opacity=0.5,
            popup=folium.Popup(
                f"track_id: {obs.track_id}<br>interp_method: {obs.interp_method}"
                f"<br>sigma_m: {obs.sigma_m:.1f}",
                max_width=250,
            ),
        ).add_to(layer)
        if obs.sigma_m > 0:
            folium.Circle(
                location=(obs.lat, obs.lon),
                radius=obs.sigma_m,
                color="blue",
                fill=False,
                opacity=0.3,
            ).add_to(layer)
    layer.add_to(m)
    return predicted_by_track_id


def _add_association_layer(
    m: folium.Map,
    matches: list[MatchRecord],
    sar_obs: list[SarObservation],
    predicted_by_track_id: dict[str, tuple[float, float]],
) -> None:
    sar_by_det_id = {o.det_id: o for o in sar_obs}
    layer = folium.FeatureGroup(name="Associations", show=True)
    for match in matches:
        sar = sar_by_det_id.get(match.det_id)
        predicted = predicted_by_track_id.get(match.track_id)
        if sar is None or predicted is None:
            continue
        folium.PolyLine(
            [(sar.lat, sar.lon), predicted],
            color="gray",
            weight=1,
            opacity=0.7,
            tooltip=f"confidence: {match.confidence:.2f}, margin: {match.margin:.2f}",
        ).add_to(layer)
    layer.add_to(m)


def _add_anomaly_layers(m: folium.Map, anomalies: list[AnomalyRecord]) -> None:
    by_type: dict[str, list[AnomalyRecord]] = {}
    for record in anomalies:
        by_type.setdefault(str(record.anomaly_type), []).append(record)

    for anomaly_type, records in by_type.items():
        layer = folium.FeatureGroup(name=f"Anomaly: {anomaly_type}", show=False)
        for record in records:
            if record.lon is None or record.lat is None:
                continue
            evidence_html = "<br>".join(record.evidence)
            folium.CircleMarker(
                location=(record.lat, record.lon),
                radius=6,
                color=_ANOMALY_COLOR.get(anomaly_type, "black"),
                fill=True,
                fill_opacity=0.7,
                popup=folium.Popup(
                    f"<b>{anomaly_type}</b><br>score: {record.score:.2f}"
                    f"<br>confidence: {record.confidence:.2f}"
                    f"<br>{evidence_html}<br><i>{REVIEW_PRIORITY_LABEL}</i>",
                    max_width=300,
                ),
            ).add_to(layer)
        layer.add_to(m)


def _anomaly_table_html(anomalies: list[AnomalyRecord]) -> str:
    rows = sorted(anomalies, key=lambda r: r.score, reverse=True)
    row_html = "".join(
        f"<tr><td>{r.det_id or r.track_id or ''}</td><td>{r.anomaly_type}</td>"
        f"<td>{r.score:.2f}</td><td>{'; '.join(r.evidence)}</td></tr>"
        for r in rows
    )
    return f"""
    <div style="position: fixed; bottom: 10px; left: 10px; z-index: 9999;
                background: white; max-height: 250px; overflow-y: auto;
                border: 1px solid #999; padding: 6px; font-size: 11px;
                max-width: 500px;">
      <b>Anomalies ({len(rows)}) - {REVIEW_PRIORITY_LABEL}</b>
      <table>
        <tr><th>id</th><th>type</th><th>score</th><th>evidence</th></tr>
        {row_html}
      </table>
    </div>
    """


_LEGEND_HTML = f"""
<div style="position: fixed; bottom: 10px; right: 10px; z-index: 9999;
            background: white; border: 1px solid #999; padding: 8px;
            font-size: 12px;">
  <b>Legend</b><br>
  <span style="color:green;">&#9679;</span> matched detection<br>
  <span style="color:orange;">&#9679;</span> unmatched detection<br>
  <span style="color:beige;">&#9679;</span> ambiguous detection<br>
  <span style="color:blue;">&#9679;</span> AIS track / position<br>
  <span style="color:gray;">&#9472;</span> association, with confidence<br>
  <i>anomaly score = {REVIEW_PRIORITY_LABEL}</i>
</div>
"""


def build_map(
    sar_obs: list[SarObservation],
    ais_obs: list[AisObservation],
    tracks: dict[str, pd.DataFrame],
    matches: list[MatchRecord],
    unmatched: list[UnmatchedDetectionRecord],
    anomalies: list[AnomalyRecord],
    out_path: Path,
) -> Path:
    center = _map_center(sar_obs, ais_obs)
    m = folium.Map(location=center, zoom_start=10, tiles="OpenStreetMap")

    _add_detection_layers(m, sar_obs, matches, unmatched)
    predicted_by_track_id = _add_track_layers(m, tracks, ais_obs)
    _add_association_layer(m, matches, sar_obs, predicted_by_track_id)
    _add_anomaly_layers(m, anomalies)

    folium.LayerControl(collapsed=False).add_to(m)
    m.get_root().html.add_child(folium.Element(_LEGEND_HTML))
    m.get_root().html.add_child(folium.Element(_anomaly_table_html(anomalies)))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_path))
    return out_path
