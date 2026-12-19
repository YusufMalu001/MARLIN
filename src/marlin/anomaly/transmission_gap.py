"""Category 5: transmission discontinuity.

Pure statistics, no ML detector - the task itself frames this one as
statistical. Each track's own historical reporting-gap durations build a
median/MAD baseline; a new gap is flagged by how many robust standard
deviations it sits above that track's own baseline. A track with too few
gaps to self-baseline falls back to a fixed duration threshold - a disclosed
degenerate case, not hidden, same pattern as `marlin.anomaly.loitering`'s
small-class-group fallback.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from marlin.anomaly.schemas import AnomalyRecord, AnomalyType, TransmissionGapConfig
from marlin.anomaly.trajectory_features import reporting_gaps_s


def score_transmission_gaps(
    tracks: dict[str, pd.DataFrame],
    scene_id: str,
    config: TransmissionGapConfig | None = None,
) -> list[AnomalyRecord]:
    config = config or TransmissionGapConfig()

    output = []
    for track_id, track in tracks.items():
        gaps = reporting_gaps_s(track)
        if gaps.size == 0:
            continue

        if gaps.size >= config.min_gaps_for_self_baseline:
            median = float(np.median(gaps))
            mad = float(np.median(np.abs(gaps - median)))
            baseline_description = f"track's own median gap {median:.0f}s"
        else:
            median = config.fallback_gap_threshold_s
            mad = 0.0
            baseline_description = f"fallback threshold {config.fallback_gap_threshold_s:.0f}s"

        worst_idx = int(np.argmax(gaps))
        worst_gap = float(gaps[worst_idx])

        if mad == 0:
            # No self-baseline spread (or the fallback case): flag only when
            # the gap clearly exceeds the baseline/fallback threshold.
            score = float(np.clip(worst_gap / (2.0 * median) - 0.5, 0.0, 1.0)) if median else 0.0
        else:
            z = (worst_gap - median) / (config.mad_consistency_constant * mad)
            score = float(np.clip(z / config.gap_zscore_scale, 0.0, 1.0))

        fix_before_gap = track.iloc[worst_idx]
        output.append(
            AnomalyRecord(
                anomaly_type=AnomalyType.TRANSMISSION_GAP,
                scene_id=scene_id,
                track_id=track_id,
                time=fix_before_gap["timestamp"],
                lon=float(fix_before_gap["lon"]),
                lat=float(fix_before_gap["lat"]),
                score=score,
                confidence=1.0,
                review_recommended=score >= config.review_threshold,
                evidence=[
                    f"largest gap {worst_gap:.0f}s vs {baseline_description}",
                    f"{gaps.size} total reporting intervals observed for this track",
                ],
                contributing_features={
                    "worst_gap_s": worst_gap,
                    "baseline_median_s": median,
                    "baseline_mad_s": mad,
                    "n_gaps_observed": float(gaps.size),
                },
            )
        )
    return output
