"""Scene density statistics: vessels per 1000 km^2, and a sparse/dense tag
relative to a given set of scenes (used for sparse-vs-dense evaluation)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from marlin.data.schemas import SceneDensity, Split


def compute_scene_density(
    scene_id: str,
    split: Split,
    labels_for_scene: pd.DataFrame,
    width_px: int,
    height_px: int,
    pixel_size_m: float,
) -> SceneDensity:
    """`labels_for_scene` must already be filtered to this one scene_id (see
    `marlin.data.labels.labels_for_scene`). Only rows with `is_vessel == True`
    count towards the density — per CLAUDE.md, we never inflate vessel counts
    with ambiguous (`is_vessel` unknown/NaN) detections."""
    area_km2 = (width_px * pixel_size_m) * (height_px * pixel_size_m) / 1e6
    if area_km2 <= 0:
        raise ValueError(f"scene '{scene_id}' has non-positive area ({area_km2} km^2)")

    if "is_vessel" in labels_for_scene.columns:
        n_vessels = int((labels_for_scene["is_vessel"] == True).sum())  # noqa: E712
    else:
        n_vessels = 0

    return SceneDensity(
        scene_id=scene_id,
        split=split,
        n_vessels=n_vessels,
        area_km2=area_km2,
        vessels_per_1000_km2=n_vessels / area_km2 * 1000.0,
    )


def tag_density(densities: list[SceneDensity]) -> list[SceneDensity]:
    """Tags each scene "sparse" or "dense" relative to the *median*
    vessels_per_1000_km2 within the given list — this is a relative tag for
    building a sparse-vs-dense evaluation split, not an absolute threshold."""
    if not densities:
        return []
    values = sorted(d.vessels_per_1000_km2 for d in densities)
    mid = len(values) // 2
    median = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2.0

    return [
        d.model_copy(
            update={"density_tag": "sparse" if d.vessels_per_1000_km2 <= median else "dense"}
        )
        for d in densities
    ]


def write_scene_stats(densities: list[SceneDensity], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([d.model_dump() for d in densities])
    df.to_csv(path, index=False)
