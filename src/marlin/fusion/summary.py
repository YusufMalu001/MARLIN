"""Aggregate statistics over a batch of `AssociationResult`s — for ablations
(P7) and reporting (P10), never a report metric by itself."""

from __future__ import annotations

from collections import Counter

from marlin.fusion.schemas import AssociationResult, AssociationStatus


def summarize_associations(results: list[AssociationResult]) -> dict:
    n_total = len(results)
    matched = [r for r in results if r.status == AssociationStatus.MATCHED]
    unmatched = [r for r in results if r.status == AssociationStatus.UNMATCHED]
    reason_counts = Counter(r.unmatched_reason.value for r in unmatched if r.unmatched_reason)

    match_rate = len(matched) / n_total if n_total else 0.0
    mean_distance_m = sum(r.distance_m for r in matched) / len(matched) if matched else None
    mean_ais_uncertainty_m = (
        sum(r.ais_uncertainty_m for r in matched) / len(matched) if matched else None
    )

    return {
        "n_total": n_total,
        "n_matched": len(matched),
        "n_unmatched": len(unmatched),
        "match_rate": match_rate,
        "unmatched_reason_counts": dict(reason_counts),
        "mean_distance_m": mean_distance_m,
        "mean_ais_uncertainty_m": mean_ais_uncertainty_m,
    }
