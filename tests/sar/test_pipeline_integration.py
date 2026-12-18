"""End-to-end check: synthetic scene -> tiling -> CFAR detection -> NMS merge
-> match against labels, tying marlin.data and marlin.sar together."""

from pathlib import Path

from marlin.data.scene import XView3Scene
from marlin.data.synthetic import generate_synthetic_scene
from marlin.data.tiling import generate_tile_grid
from marlin.sar.detector import detect_in_scene
from marlin.sar.metrics import match_detections_to_labels
from marlin.sar.schemas import CFARConfig, NMSConfig


def test_full_sar_detection_pipeline(tmp_path: Path):
    labels = generate_synthetic_scene(
        tmp_path, "scene_full", height=600, width=600, n_vessels=10, seed=3, vessel_signal_db=25.0
    )
    scene = XView3Scene.open(tmp_path, "scene_full")
    tiles = generate_tile_grid(scene.height, scene.width, tile_size=256, overlap=0.25)
    assert len(tiles) > 1

    detections = detect_in_scene(
        scene,
        tiles,
        cfar_config=CFARConfig(threshold_factor=3.0),
        nms_config=NMSConfig(min_distance_px=5.0),
    )

    result = match_detections_to_labels(detections, labels, max_distance_px=3.0)

    # this is a classical-CV baseline on synthetic data, not a claim about real
    # xView3 performance — just a sanity bound that the pipeline actually works.
    assert result.recall >= 0.5
    assert result.n_detections > 0
