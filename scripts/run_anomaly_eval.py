"""Prompt 8: evaluation of marlin.anomaly's five categories over simulated
scenarios built on real xView3 TRAIN-split vessel positions (data/train.csv).
SIMULATION-BASED - see marlin.anomaly.evaluation's own caveat: this measures
whether each detector recovers anomalies the simulator planted, never
real-world anomaly detection performance.

Usage:
    python scripts/run_anomaly_eval.py [config_path]

Verify:
    python scripts/run_anomaly_eval.py configs/run_anomaly_eval.yaml
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from marlin.ais.tracks import build_tracks  # noqa: E402
from marlin.anomaly.evaluation import (  # noqa: E402
    InjectionConfig,
    compare_ais_only_vs_sar_ais,
    evaluate_category,
    inject_synthetic_anomalies,
)
from marlin.anomaly.loitering import score_loitering  # noqa: E402
from marlin.anomaly.output import write_anomalies_csv, write_anomalies_geojson  # noqa: E402
from marlin.anomaly.route_deviation import score_route_deviation  # noqa: E402
from marlin.anomaly.schemas import AnomalyType  # noqa: E402
from marlin.anomaly.speed_anomaly import score_speed_anomaly  # noqa: E402
from marlin.anomaly.transmission_gap import score_transmission_gaps  # noqa: E402
from marlin.anomaly.unmatched_scoring import score_unmatched  # noqa: E402
from marlin.data.labels import load_labels_csv  # noqa: E402
from marlin.data.observations import classify_length, sar_observations_from_detections  # noqa: E402
from marlin.fusion.schemas import UnmatchedDetectionRecord, UnmatchedReason  # noqa: E402
from marlin.fusion.simulate import PRESETS, generate_scenario  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402

ACQUISITION_TIME = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
CATEGORIES = [
    AnomalyType.LOITERING,
    AnomalyType.ROUTE_DEVIATION,
    AnomalyType.SPEED_ANOMALY,
    AnomalyType.TRANSMISSION_GAP,
]


def build_unmatched_records(scenario, sar_obs) -> list[UnmatchedDetectionRecord]:
    """Not every vessel in a simulated scenario has an AIS track - the
    ground_truth frame's own `reason` column already encodes "no_ais" vs
    an injected-density extra. A simple, honest stand-in for Module C's
    full association output: a detection with no matching mmsi becomes
    `no_ais_available`, since this script evaluates Module D, not C."""
    unmatched = scenario.ground_truth[scenario.ground_truth["mmsi"].isna()]
    return [
        UnmatchedDetectionRecord(
            det_id=row.det_id,
            reason=UnmatchedReason.NO_AIS_AVAILABLE,
            evidence="no AIS-equipped track generated for this vessel in the simulation",
        )
        for row in unmatched.itertuples()
    ]


def main(config_path: Path) -> None:
    config = RunConfig.from_yaml(config_path)
    p = config.params
    out_dir = config.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels_csv(Path(p["labels_root"]) / "train.csv")
    preset = PRESETS[p["preset"]]

    all_records: dict[AnomalyType, list] = {c: [] for c in CATEGORIES}
    all_events = []
    unmatched_results = {"n_flipped_to_review": 0, "n_flipped_away_from_review": 0, "n_total": 0}

    for scene_id in p["train_scenes"]:
        vessels = labels[(labels["scene_id"] == scene_id) & (labels["is_vessel"])]
        scenario = generate_scenario(vessels, ACQUISITION_TIME, preset)

        tracks = build_tracks(scenario.ais_messages)
        injection_config = InjectionConfig(
            injection_fraction=p["injection_fraction"], seed=p["injection_seed"]
        )
        modified_tracks, events = inject_synthetic_anomalies(tracks, injection_config)
        all_events.extend(events)

        vessel_class_by_track = {}
        length_by_det_id = dict(
            zip(scenario.detections["det_id"], scenario.detections["est_length_m"], strict=True)
        )
        for row in scenario.ground_truth.itertuples():
            if pd.notna(row.mmsi):
                vessel_class_by_track[row.mmsi] = classify_length(
                    length_by_det_id.get(row.det_id)
                )

        all_records[AnomalyType.LOITERING].extend(
            score_loitering(modified_tracks, scene_id, vessel_class_by_track)
        )
        all_records[AnomalyType.ROUTE_DEVIATION].extend(
            score_route_deviation(modified_tracks, scene_id)
        )
        all_records[AnomalyType.SPEED_ANOMALY].extend(
            score_speed_anomaly(modified_tracks, scene_id, vessel_class_by_track)
        )
        all_records[AnomalyType.TRANSMISSION_GAP].extend(
            score_transmission_gaps(modified_tracks, scene_id)
        )

        sar_obs = sar_observations_from_detections(scenario.detections)
        sar_by_det_id = {o.det_id: o for o in sar_obs}
        unmatched_records = build_unmatched_records(scenario, sar_obs)
        if unmatched_records:
            det_ids = [r.det_id for r in unmatched_records]
            cost_matrix = np.full((len(unmatched_records), 1), np.inf)
            comparison = compare_ais_only_vs_sar_ais(
                unmatched_records, sar_by_det_id, cost_matrix, det_ids
            )
            unmatched_results["n_flipped_to_review"] += comparison.n_flipped_to_review
            unmatched_results["n_flipped_away_from_review"] += (
                comparison.n_flipped_away_from_review
            )
            unmatched_results["n_total"] += comparison.n_total
            all_records[AnomalyType.AIS_UNMATCHED] = all_records.get(
                AnomalyType.AIS_UNMATCHED, []
            ) + score_unmatched(unmatched_records, sar_by_det_id, cost_matrix, det_ids)

    all_results_flat = [r for records in all_records.values() for r in records]
    write_anomalies_csv(all_results_flat, out_dir / "anomalies.csv")
    write_anomalies_geojson(all_results_flat, out_dir / "anomalies.geojson")

    print(f"=== Anomaly evaluation ({config.run_id}) ===")
    print("SIMULATION-BASED: measures recovery of synthetically injected anomalies, "
          "not real-world anomaly detection performance.\n")

    summary = {}
    for category in CATEGORIES:
        result = evaluate_category(all_records[category], all_events, category)
        summary[category.value] = result
        print(
            f"{category.value}: PR-AUC={result['pr_auc']:.3f} "
            f"precision@K={result['precision_at_k']:.3f} "
            f"event_level_recall={result['event_level_recall']:.3f} "
            f"(n_injected={int(result['n_injected'])})"
        )

    print(
        f"\nAIS-only vs SAR+AIS comparison (hypothesis 4): "
        f"{unmatched_results['n_flipped_to_review']} detections flipped TO review, "
        f"{unmatched_results['n_flipped_away_from_review']} flipped AWAY, "
        f"out of {unmatched_results['n_total']} total unmatched detections. "
        "This only shows the evidence changes the flag, not that it makes the flag "
        "more correct - there is no independent review-worthiness ground truth here."
    )

    with (out_dir / "results.json").open("w") as f:
        json.dump({"per_category": summary, "ais_only_vs_sar_ais": unmatched_results}, f, indent=2)

    print(f"\nWrote {out_dir / 'anomalies.csv'}, {out_dir / 'anomalies.geojson'}, "
          f"{out_dir / 'results.json'}")


if __name__ == "__main__":
    config_path = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path("configs/run_anomaly_eval.yaml")
    )
    main(config_path)
