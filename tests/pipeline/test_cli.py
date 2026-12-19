import pandas as pd
import yaml

from marlin.pipeline.cli import build_parser, cmd_demo

_LABEL_COLUMNS_NOTE = (
    "load_labels_csv checks LABEL_REQUIRED_COLUMNS; build a minimal real "
    "fixture matching that schema rather than guessing at fewer columns."
)


def _write_labels_csv(path, scene_id: str) -> None:
    from marlin.data.labels import LABEL_REQUIRED_COLUMNS

    n = 6
    columns = {
        "scene_id": [scene_id] * n,
        "detect_lon": [10.0 + 0.01 * i for i in range(n)],
        "detect_lat": [50.0 + 0.01 * i for i in range(n)],
        "vessel_length_m": [40.0, 80.0, 25.0, 150.0, 60.0, 30.0],
        "is_vessel": [True] * n,
    }
    for col in LABEL_REQUIRED_COLUMNS:
        if col not in columns:
            columns[col] = [None] * n
    pd.DataFrame(columns).to_csv(path, index=False)


def test_build_parser_accepts_demo_and_run_subcommands():
    parser = build_parser()
    demo_args = parser.parse_args(["demo", "--preset", "sparse_easy"])
    assert demo_args.command == "demo"
    assert demo_args.preset == "sparse_easy"

    run_args = parser.parse_args(["run", "--scene", "scene_a", "--ais", "ais.csv"])
    assert run_args.command == "run"
    assert run_args.scene == "scene_a"


def test_cmd_demo_end_to_end_produces_map_html(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scene_id = "scene_demo"
    labels_dir = tmp_path / "data"
    labels_dir.mkdir()
    _write_labels_csv(labels_dir / "train.csv", scene_id)

    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "run_id": "cli_demo_test",
                "seed": 0,
                "params": {
                    "labels_root": "data",
                    "split": "train",
                    "scene_id": scene_id,
                    "preset": "sparse_easy",
                    "acquisition_time": "2024-01-01T12:00:00+00:00",
                },
            }
        )
    )

    out_dir = tmp_path / "out"
    parser = build_parser()
    args = parser.parse_args(["demo", "--config", str(config_path), "--out", str(out_dir)])

    exit_code = cmd_demo(args)

    assert exit_code == 0
    assert (out_dir / "map.html").exists()
    assert (out_dir / "run_summary.json").exists()
