"""Orchestration for running `Associator`s over simulated scenarios and
collecting flat result rows - `scripts/run_ablations.py` is the only thing
that writes files; everything here is pure/in-memory so it can be unit
tested on small synthetic grids.
"""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from marlin.ais.tracks import build_tracks
from marlin.data.observations import (
    AisObservation,
    SarObservation,
    ais_observations_from_tracks,
    ais_observations_nearest_point,
    sar_observations_from_detections,
)
from marlin.eval import metrics
from marlin.fusion.associator_base import Associator
from marlin.fusion.simulate import ScenarioResult


@dataclass
class ScenarioBundle:
    """One simulated scenario's observations, in both AIS alignments: a
    motion-compensated one (Methods 2/3 - `ais_observations_from_tracks`)
    and a nearest-real-fix one (Method 1 - `ais_observations_nearest_point`).
    `marlin.fusion.calibration.ScenarioObservations` only carries the
    motion-compensated one, since calibration only ever fits Method 3; this
    is intentionally the more general twin used for evaluation, where
    Method 1 needs the other alignment."""

    sar_obs: list[SarObservation]
    ais_obs_motion: list[AisObservation]
    ais_obs_nearest: list[AisObservation]
    ground_truth: pd.DataFrame


def build_scenario_bundle(result: ScenarioResult) -> ScenarioBundle:
    sar_obs = sar_observations_from_detections(result.detections)
    if len(result.detections):
        query_time = pd.Timestamp(result.detections["acquisition_time"].iloc[0])
    else:
        query_time = pd.Timestamp.now()
    tracks = build_tracks(result.ais_messages) if not result.ais_messages.empty else {}
    return ScenarioBundle(
        sar_obs=sar_obs,
        ais_obs_motion=ais_observations_from_tracks(tracks, query_time),
        ais_obs_nearest=ais_observations_nearest_point(tracks, query_time),
        ground_truth=result.ground_truth,
    )


@dataclass
class MethodVariant:
    """One named associator configuration to evaluate. `uses_nearest_ais`
    selects which of `ScenarioBundle`'s two AIS alignments it receives -
    only Method 1 (`FixedRadiusAssociator`) is designed for the nearest-real-
    fix alignment; everything else expects motion compensation."""

    name: str
    build: Callable[[], Associator]
    uses_nearest_ais: bool = False


def run_one(variant: MethodVariant, bundle: ScenarioBundle, context: dict) -> dict:
    """Runs one variant on one scenario bundle, returning one flat results
    row: every metric in `marlin.eval.metrics` plus `context` (scene_id,
    preset, seed, ...) and wall time/throughput/peak memory for that single
    `associate()` call."""
    ais_obs = bundle.ais_obs_nearest if variant.uses_nearest_ais else bundle.ais_obs_motion
    associator = variant.build()

    tracemalloc.start()
    start = time.perf_counter()
    output = associator.associate(bundle.sar_obs, ais_obs)
    elapsed_s = time.perf_counter() - start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    n_det = len(bundle.sar_obs)
    prf1 = metrics.association_prf1(output, bundle.ground_truth)
    no_ais = metrics.no_ais_precision_recall(output, bundle.ground_truth)
    bins = metrics.reliability_bins(output, bundle.ground_truth)

    return {
        **context,
        "variant": variant.name,
        "n_detections": n_det,
        "n_ais_tracks": len(ais_obs),
        "precision": prf1["precision"],
        "recall": prf1["recall"],
        "f1": prf1["f1"],
        "assignment_accuracy": metrics.assignment_accuracy(output, bundle.ground_truth),
        "many_to_one_violations": metrics.many_to_one_violations(output),
        "ambiguous_match_rate": metrics.ambiguous_match_rate(output),
        "false_unmatched_rate": metrics.false_unmatched_rate(output, bundle.ground_truth),
        "no_ais_precision": no_ais["precision"],
        "no_ais_recall": no_ais["recall"],
        "unmatched_reason_accuracy": metrics.unmatched_reason_accuracy(
            output, bundle.ground_truth
        ),
        "expected_calibration_error": metrics.expected_calibration_error(bins),
        "wall_time_s": elapsed_s,
        "throughput_dets_per_s": n_det / elapsed_s if elapsed_s > 0 else float("inf"),
        "peak_memory_mb": peak_bytes / (1024 * 1024),
    }


def run_grid(
    scenarios: list[tuple[dict, ScenarioBundle]], variants: list[MethodVariant]
) -> pd.DataFrame:
    """`scenarios` is a list of `(context, bundle)` pairs - `context` is the
    dict of grouping columns (scene_id/preset/seed/...) attached to every
    row from that scenario. One row per (scenario, variant)."""
    rows = [
        run_one(variant, bundle, context) for context, bundle in scenarios for variant in variants
    ]
    return pd.DataFrame(rows)


def paired_bootstrap_diff(
    df: pd.DataFrame,
    variant_a: str,
    variant_b: str,
    metric: str,
    group_cols: list[str],
    n_resamples: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired bootstrap over the rows common to both variants (matched by
    `group_cols` - typically scene_id/preset/seed): mean(`metric` of
    variant_a - variant_b), plus a 95% CI from resampling the paired
    differences with replacement. `significant=True` when the CI excludes 0.
    """
    a = df[df["variant"] == variant_a].set_index(group_cols)[metric]
    b = df[df["variant"] == variant_b].set_index(group_cols)[metric]
    paired = a.index.intersection(b.index)
    diffs = (a.loc[paired] - b.loc[paired]).to_numpy()

    if len(diffs) == 0:
        return {
            "variant_a": variant_a,
            "variant_b": variant_b,
            "metric": metric,
            "n_pairs": 0,
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "significant": False,
        }

    rng = np.random.default_rng(seed)
    resampled_means = np.array(
        [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(n_resamples)]
    )
    ci_low, ci_high = np.percentile(resampled_means, [2.5, 97.5])

    return {
        "variant_a": variant_a,
        "variant_b": variant_b,
        "metric": metric,
        "n_pairs": len(diffs),
        "mean_diff": float(diffs.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "significant": bool(ci_low > 0 or ci_high < 0),
    }
