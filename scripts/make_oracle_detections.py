"""Turns real ground-truth labels into a detections file with the exact same
schema `scripts/detect_scene.py` writes, by injecting realistic noise
(position jitter, missed detections, false positives). This is a
training-independent fallback: downstream work (fusion, review-priority
scoring, maps) is never blocked on real YOLO training finishing. These are
NOT real detections - never report oracle-derived numbers as detector
performance.

Usage:
    python scripts/make_oracle_detections.py [config_path]

Verify:
    python scripts/make_oracle_detections.py configs/oracle_detections.yaml
    cat outputs/oracle_detections_v1/detections/590dd08f71056cacv/detections.parquet
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from detect_scene import write_detections  # noqa: E402

from marlin.data.labels import labels_for_scene, load_labels_csv  # noqa: E402
from marlin.data.scene import XView3Scene  # noqa: E402
from marlin.pipeline.config import RunConfig  # noqa: E402
from marlin.sar.schemas import SARDetection  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/oracle_detections.yaml")


def _jittered_detection(
    scene: XView3Scene,
    label_row,
    jitter_std_px: float,
    score_range: tuple[float, float],
    rng: random.Random,
) -> SARDetection:
    row = label_row["detect_scene_row"] + rng.gauss(0.0, jitter_std_px)
    col = label_row["detect_scene_column"] + rng.gauss(0.0, jitter_std_px)
    row = min(max(row, 0), scene.height - 1)
    col = min(max(col, 0), scene.width - 1)
    lon, lat = scene.pixel_to_lonlat(row, col)

    vessel_length_m = label_row.get("vessel_length_m")
    est_length_m = (
        float(vessel_length_m) if vessel_length_m == vessel_length_m else None  # NaN check
    )

    return SARDetection(
        scene_id=scene.scene_id,
        detect_scene_row=int(round(row)),
        detect_scene_column=int(round(col)),
        lon=lon,
        lat=lat,
        score=rng.uniform(*score_range),
        detector="oracle",
        channel="n/a",
        est_length_m=est_length_m,
        pos_uncertainty_m=jitter_std_px * scene.pixel_size_m,
    )


def _false_positive(
    scene: XView3Scene, score_range: tuple[float, float], rng: random.Random
) -> SARDetection:
    row = rng.uniform(0, scene.height - 1)
    col = rng.uniform(0, scene.width - 1)
    lon, lat = scene.pixel_to_lonlat(row, col)
    return SARDetection(
        scene_id=scene.scene_id,
        detect_scene_row=int(round(row)),
        detect_scene_column=int(round(col)),
        lon=lon,
        lat=lat,
        score=rng.uniform(*score_range),
        detector="oracle",
        channel="n/a",
        pos_uncertainty_m=None,
    )


def make_oracle_detections_for_scene(
    scene: XView3Scene,
    scene_labels,
    *,
    drop_rate: float,
    jitter_std_px: float,
    n_false_positives: int,
    kept_detection_score_range: tuple[float, float],
    false_positive_score_range: tuple[float, float],
    rng: random.Random,
) -> list[SARDetection]:
    vessel_labels = scene_labels[scene_labels["is_vessel"] == True]  # noqa: E712

    detections: list[SARDetection] = []
    for _, label_row in vessel_labels.iterrows():
        if rng.random() < drop_rate:
            continue
        detections.append(
            _jittered_detection(
                scene, label_row, jitter_std_px, kept_detection_score_range, rng
            )
        )

    for _ in range(n_false_positives):
        detections.append(_false_positive(scene, false_positive_score_range, rng))

    return detections


def main(config_path: Path) -> None:
    config = RunConfig.from_yaml(config_path)
    p = config.params
    rng = random.Random(config.seed)

    train_labels = load_labels_csv(Path(p["labels_root"]) / "train.csv")
    val_labels = load_labels_csv(Path(p["labels_root"]) / "validation.csv")

    scene_specs = [("train", s, train_labels) for s in p["train_scenes"]] + [
        ("validation", s, val_labels) for s in p["val_scenes"]
    ]

    for split, scene_id, labels in scene_specs:
        scene = XView3Scene.open(Path(p["data_root"]) / split, scene_id)
        scene_labels = labels_for_scene(labels, scene_id)

        detections = make_oracle_detections_for_scene(
            scene,
            scene_labels,
            drop_rate=p["drop_rate"],
            jitter_std_px=p["jitter_std_px"],
            n_false_positives=p["n_false_positives_per_scene"],
            kept_detection_score_range=tuple(p["kept_detection_score_range"]),
            false_positive_score_range=tuple(p["false_positive_score_range"]),
            rng=rng,
        )
        with_ids = [
            d.model_copy(update={"det_id": f"{scene_id}_{i}"}) for i, d in enumerate(detections)
        ]

        out_dir = config.output_dir() / "detections" / scene_id
        parquet_path, geojson_path = write_detections(with_ids, out_dir)
        print(f"{scene_id}: {len(with_ids)} oracle detections -> {parquet_path}")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH
    main(path)
