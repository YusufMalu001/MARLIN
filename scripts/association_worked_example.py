"""A small, hand-built scene demonstrating `UncertaintyAwareAssociator`
end to end: prints the full cost matrix, the gate, the Hungarian
assignment, and each match's confidence/margin/ambiguous flag - the
"worked example with the cost matrix" requested alongside Method 3's
tests. Mirrors `tests/fusion/test_engine.py`'s hand-built-fixture style.

Usage:
    python scripts/association_worked_example.py
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from marlin.ais.schemas import InterpolationMethod  # noqa: E402
from marlin.data.observations import AisObservation, SarObservation, VesselClass  # noqa: E402
from marlin.fusion.schemas import UncertaintyAwareConfig  # noqa: E402
from marlin.fusion.uncertainty_aware_associator import UncertaintyAwareAssociator  # noqa: E402

TIME = datetime(2024, 1, 1, tzinfo=UTC)

# Four detections, three AIS candidates, deliberately built so:
#  - A is a clean, close match to track1.
#  - B and C both sit near track2 (contention: only one can win it).
#  - D has no nearby candidate at all (should end up no_ais_available).
SAR_OBSERVATIONS = [
    SarObservation(
        det_id="A", scene_id="demo", lon=10.0000, lat=20.0000, time=TIME,
        score=0.95, sigma_m=15.0, est_length_m=80.0,
    ),
    SarObservation(
        det_id="B", scene_id="demo", lon=10.0050, lat=20.0000, time=TIME,
        score=0.9, sigma_m=15.0, est_length_m=12.0,
    ),
    SarObservation(
        det_id="C", scene_id="demo", lon=10.0052, lat=20.0000, time=TIME,
        score=0.88, sigma_m=15.0, est_length_m=120.0,
    ),
    SarObservation(
        det_id="D", scene_id="demo", lon=10.5000, lat=20.0000, time=TIME,
        score=0.4, sigma_m=15.0, est_length_m=None,
    ),
]

AIS_OBSERVATIONS = [
    AisObservation(
        track_id="track1", time=TIME, lon=10.0002, lat=20.0000, sigma_m=10.0,
        interp_method=InterpolationMethod.LINEAR, gap_s=30.0, vessel_class=VesselClass.LARGE,
    ),
    AisObservation(
        track_id="track2", time=TIME, lon=10.0049, lat=20.0000, sigma_m=10.0,
        interp_method=InterpolationMethod.LINEAR, gap_s=30.0, vessel_class=VesselClass.SMALL,
    ),
    AisObservation(
        track_id="track3", time=TIME, lon=10.0051, lat=20.0000, sigma_m=10.0,
        interp_method=InterpolationMethod.LINEAR, gap_s=30.0, vessel_class=VesselClass.LARGE,
    ),
]


def main() -> None:
    # Uses UncertaintyAwareConfig's untuned defaults, not configs/weights.yaml -
    # this demo is about the cost model's mechanics (gating, renormalization,
    # global assignment, ambiguity), not about reporting calibrated numbers.
    associator = UncertaintyAwareAssociator(UncertaintyAwareConfig(max_gate_m=2_000.0))
    output = associator.associate(SAR_OBSERVATIONS, AIS_OBSERVATIONS)

    print("Cost matrix (rows=detections, columns=tracks):")
    header = "        " + "".join(f"{tid:>12}" for tid in output.track_ids)
    print(header)
    for det_id, row in zip(output.det_ids, output.cost_matrix, strict=True):
        cells = "".join(
            f"{value:>12.3f}" if value != float("inf") else f"{'inf':>12}" for value in row
        )
        print(f"{det_id:>8}{cells}")

    print("\nMatches:")
    for match in output.matches:
        print(
            f"  {match.det_id} -> {match.track_id}: cost={match.cost:.3f}, "
            f"confidence={match.confidence:.3f}, margin={match.margin:.3f}, "
            f"ambiguous={match.ambiguous}"
        )

    print("\nUnmatched detections:")
    for unmatched in output.unmatched_detections:
        print(f"  {unmatched.det_id}: {unmatched.reason.value} ({unmatched.evidence})")

    print("\nUnmatched tracks:", output.unmatched_tracks)


if __name__ == "__main__":
    main()
