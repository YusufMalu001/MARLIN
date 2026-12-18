"""End-to-end check: synthetic scene -> CFAR detection -> association against
AIS tracks built for only half the vessels, tying marlin.data, marlin.sar,
marlin.ais, and marlin.fusion together."""

from datetime import UTC, datetime

import pandas as pd

from marlin.data.scene import XView3Scene
from marlin.data.synthetic import generate_synthetic_scene
from marlin.data.tiling import generate_tile_grid
from marlin.fusion.engine import associate_detections
from marlin.fusion.schemas import AssociationStatus
from marlin.sar.detector import detect_in_scene
from marlin.sar.schemas import NMSConfig

SCENE_TIME = datetime(2024, 6, 1, tzinfo=UTC)


def test_full_sar_ais_fusion_pipeline(tmp_path):
    labels = generate_synthetic_scene(
        tmp_path, "scene_fusion", height=400, width=400, n_vessels=6, seed=5, vessel_signal_db=25.0
    )
    scene = XView3Scene.open(tmp_path, "scene_fusion")
    tiles = generate_tile_grid(scene.height, scene.width, tile_size=200, overlap=0.25)
    detections = detect_in_scene(scene, tiles, nms_config=NMSConfig(min_distance_px=5.0))
    assert len(detections) > 0

    # AIS tracks for only every other labeled vessel, exactly at the scene's
    # position and acquisition time; the rest get no AIS coverage at all.
    tracks = {}
    for i, (_, label) in enumerate(labels.iterrows()):
        if i % 2 == 0:
            mmsi = f"mmsi_{i}"
            tracks[mmsi] = pd.DataFrame(
                [
                    {
                        "mmsi": mmsi,
                        "timestamp": pd.Timestamp(SCENE_TIME),
                        "lat": label["detect_lat"],
                        "lon": label["detect_lon"],
                    }
                ]
            )

    results = associate_detections(detections, tracks, SCENE_TIME)

    assert len(results) == len(detections)
    matched = [r for r in results if r.status == AssociationStatus.MATCHED]
    unmatched = [r for r in results if r.status == AssociationStatus.UNMATCHED]

    assert len(matched) > 0
    assert len(unmatched) > 0
    # an AIS-unmatched observation always carries a hypothesis, never silence
    assert all(r.unmatched_reason is not None for r in unmatched)
    # true one-to-one: no mmsi claimed by two different detections
    matched_mmsis = [r.matched_mmsi for r in matched]
    assert len(matched_mmsis) == len(set(matched_mmsis))
