"""The `marlin` command: `marlin run` (a real SAR scene, with an optional
real AIS CSV) and `marlin demo` (a fully simulated scenario, built from
real xView3 vessel positions - the realistic, demoable path, since no real
AIS file ships with this repo; see PROGRESS.md).
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from marlin.data.labels import load_labels_csv
from marlin.fusion.simulate import PRESETS, generate_scenario
from marlin.pipeline.config import RunConfig
from marlin.pipeline.orchestrator import run_from_real_scene, run_from_scenario
from marlin.pipeline.schemas import RunSummary

DEFAULT_PIPELINE_CONFIG = Path("configs/pipeline.yaml")


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def _default_out_dir(run_id: str) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("outputs") / f"run_{run_id}_{timestamp}"


def _print_summary(summary: RunSummary, out_dir: Path) -> None:
    print(f"=== marlin run ({summary.run_id}, mode={summary.mode}) ===")
    print(f"scene: {summary.scene_id}")
    print(f"detections: {summary.n_detections}  tracks: {summary.n_tracks}")
    print(
        f"matched: {summary.n_matched}  ambiguous: {summary.n_ambiguous}  "
        f"unmatched: {summary.n_unmatched}"
    )
    print(f"anomalies by category: {summary.n_anomalies_by_category}")
    print(f"\nopen {out_dir / 'map.html'} to view the interactive map")


def cmd_demo(args: argparse.Namespace) -> int:
    _configure_logging()
    config_path = args.config or DEFAULT_PIPELINE_CONFIG
    config = RunConfig.from_yaml(config_path)
    p = config.params

    preset_name = args.preset or p.get("preset", "dense_hard")
    labels = load_labels_csv(Path(p["labels_root"]) / f"{p.get('split', 'train')}.csv")
    scene_id = args.scene_id or p["scene_id"]
    vessels = labels[(labels["scene_id"] == scene_id) & (labels["is_vessel"])]
    if vessels.empty:
        print(f"error: no vessel labels found for scene_id={scene_id}", file=sys.stderr)
        return 1

    acquisition_time = datetime.fromisoformat(
        p.get("acquisition_time", "2024-01-01T12:00:00+00:00")
    )
    result = generate_scenario(vessels, acquisition_time, PRESETS[preset_name])

    out_dir = Path(args.out) if args.out else _default_out_dir(config.run_id)
    summary = run_from_scenario(result, config, Path(config_path), out_dir)
    _print_summary(summary, out_dir)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    _configure_logging()
    config_path = Path(args.config) if args.config else DEFAULT_PIPELINE_CONFIG
    config = RunConfig.from_yaml(config_path)

    out_dir = Path(args.out) if args.out else _default_out_dir(config.run_id)
    ais_path = Path(args.ais) if args.ais else None

    try:
        summary = run_from_real_scene(
            scene_id=args.scene,
            split=args.split,
            ais_path=ais_path,
            config=config,
            config_path=config_path,
            out_dir=out_dir,
            weights_path=args.weights,
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    _print_summary(summary, out_dir)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="marlin")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="run the full pipeline on a real SAR scene")
    run_parser.add_argument("--scene", required=True, help="scene_id under data/raw/<split>/")
    run_parser.add_argument("--split", default="validation", choices=["train", "validation"])
    run_parser.add_argument("--ais", default=None, help="path to a real AIS CSV")
    run_parser.add_argument(
        "--weights",
        default=None,
        help=(
            "explicit detector weights .pt path (default: resolve_weights_path()'s "
            "pre-crash-only default - pass this to use the real best checkpoint across "
            "a resumed training chain instead)"
        ),
    )
    run_parser.add_argument(
        "--config", default=None, help="config YAML (default configs/pipeline.yaml)"
    )
    run_parser.add_argument(
        "--out", default=None, help="output dir (default outputs/run_<id>_<ts>/)"
    )
    run_parser.set_defaults(func=cmd_run)

    demo_parser = subparsers.add_parser(
        "demo", help="run the full pipeline on a simulated scenario"
    )
    demo_parser.add_argument("--preset", default=None, choices=list(PRESETS))
    demo_parser.add_argument("--scene-id", default=None)
    demo_parser.add_argument(
        "--config", default=None, help="config YAML (default configs/pipeline.yaml)"
    )
    demo_parser.add_argument(
        "--out", default=None, help="output dir (default outputs/run_<id>_<ts>/)"
    )
    demo_parser.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
