"""Fine-tunes YOLO on the tiled dataset `scripts/build_yolo_dataset.py` writes.

Always runs a tiny smoke test first (few images, `smoke_epochs` epoch(s), small
`imgsz`), synchronously, to prove the training pipeline works end to end
before committing CPU time to a real run. The real run is then launched as a
background subprocess, logging to `outputs/detector/<run_id>/train.log`, and
this script returns immediately without waiting on it.

Usage:
    python scripts/train_detector.py [config_path]
    python scripts/train_detector.py [config_path] --launch-resume   # after a crash

Verify (smoke test only, synchronous, prints its own result):
    python scripts/train_detector.py configs/detector_yolo.yaml
    cat outputs/detector/detector_yolo_v1/train.log   # once the real run starts logging

If the background run dies (e.g. the kernel's OOM killer, or a machine reboot),
`--launch-resume` continues from the most recent run's `weights/last.pt` for
whatever epochs remain of the configured total. Each resume gets its own run
directory and log file (`train_resumed.log`, `train_resumed_2.log`, ...), chained
so repeated crashes/resumes never overwrite an earlier run's log, and the epoch
count remaining is computed from every run in the chain, not just the latest one.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import yaml  # noqa: E402

from marlin.pipeline.config import RunConfig  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/detector_yolo.yaml")


def _make_smoke_dataset(dataset_dir: Path, smoke_dir: Path, max_images: int) -> Path:
    """Symlinks the first `max_images` train/val tiles into a tiny dataset so
    the smoke test runs in seconds, not minutes, while still exercising the
    real training code path end to end."""
    for split in ("train", "val"):
        images_src = dataset_dir / "images" / split
        labels_src = dataset_dir / "labels" / split
        images_dst = smoke_dir / "images" / split
        labels_dst = smoke_dir / "labels" / split
        images_dst.mkdir(parents=True, exist_ok=True)
        labels_dst.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(images_src.glob("*.png"))[:max_images]
        for image_path in image_paths:
            label_path = labels_src / image_path.with_suffix(".txt").name
            for src, dst_dir in ((image_path, images_dst), (label_path, labels_dst)):
                dst = dst_dir / src.name
                if not dst.exists():
                    dst.symlink_to(src.resolve())

    data_yaml = {
        "path": str(smoke_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": {0: "vessel"},
    }
    data_yaml_path = smoke_dir / "data.yaml"
    with data_yaml_path.open("w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)
    return data_yaml_path


def _run_training(
    *,
    data_yaml_path: Path,
    base_weights: str,
    imgsz: int,
    epochs: int,
    batch: int,
    augmentation: dict,
    seed: int,
    out_dir: Path,
    run_name: str,
    device: str,
) -> float:
    from ultralytics import YOLO

    model = YOLO(base_weights)
    t0 = time.monotonic()
    model.train(
        data=str(data_yaml_path),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        seed=seed,
        # ultralytics joins a *relative* project path onto its own global
        # settings.json runs_dir (which can point anywhere on the machine,
        # unrelated to this repo) - always pass an absolute path so output
        # actually lands under our own outputs/<run_id>/, not elsewhere.
        project=str(out_dir.resolve()),
        name=run_name,
        exist_ok=True,
        verbose=False,
        **augmentation,
    )
    return time.monotonic() - t0


def _completed_epochs(results_csv: Path) -> int:
    """How many epochs actually completed (and validated) in a previous run,
    read from ultralytics' own `results.csv` - one data row per completed
    epoch, plus a header. 0 if the file doesn't exist (nothing completed)."""
    if not results_csv.exists():
        return 0
    with results_csv.open() as f:
        lines = [line for line in f if line.strip()]
    return max(len(lines) - 1, 0)


def _run_chain(out_dir: Path) -> list[Path]:
    """Every run directory in the resume chain, oldest first: `train`, then
    `train_resumed`, `train_resumed_2`, ... Each resume restarts ultralytics'
    own epoch numbering at 1 in a fresh directory, so the chain - not any one
    run's `results.csv` - is what tells us how many epochs have *really*
    completed, and which checkpoint is the most recent."""
    chain = []
    idx = 0
    while True:
        name = "train" if idx == 0 else ("train_resumed" if idx == 1 else f"train_resumed_{idx}")
        path = out_dir / name
        if not path.exists():
            break
        chain.append(path)
        idx += 1
    return chain


def _next_run_name(out_dir: Path) -> str:
    idx = len(_run_chain(out_dir))
    return "train" if idx == 0 else ("train_resumed" if idx == 1 else f"train_resumed_{idx}")


def launch_resume(config_path: Path) -> None:
    """Launches a background run continuing from the resume chain's most
    recent `weights/last.pt` for whatever epochs remain of the configured
    total - for recovering from a crash (e.g. the kernel's OOM killer, or a
    machine reboot) without starting over from the base weights. Each resume
    gets its own run directory and log file, chained via `_run_chain`, so
    repeated crashes/resumes never overwrite an earlier run's log."""
    config = RunConfig.from_yaml(config_path)
    p = config.params
    out_dir = config.output_dir()

    chain = _run_chain(out_dir)
    if not chain:
        raise FileNotFoundError(f"no previous run found to resume under {out_dir}")
    weights_path = chain[-1] / "weights" / "last.pt"
    if not weights_path.exists():
        raise FileNotFoundError(f"no checkpoint to resume from: {weights_path}")

    completed = sum(_completed_epochs(run_dir / "results.csv") for run_dir in chain)
    remaining = max(p["epochs"] - completed, 1)
    run_name = _next_run_name(out_dir)
    print(f"resuming from {weights_path} ({completed} epochs already completed, "
          f"{remaining} remaining, this run: {run_name})")

    log_path = out_dir / f"{run_name}.log"
    cmd = [sys.executable, str(Path(__file__).resolve()), str(config_path), "--mode", "resume"]
    with log_path.open("w") as log_file:
        subprocess.Popen(  # noqa: S603 - fixed, locally-defined command, not user input
            cmd, stdout=log_file, stderr=subprocess.STDOUT
        )
    print(f"launched resumed training: {' '.join(cmd)}")
    print(f"logging to: {log_path}")


def main(config_path: Path) -> None:
    import torch

    config = RunConfig.from_yaml(config_path)
    p = config.params
    out_dir = config.output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = Path(p["dataset_dir"])
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    smoke_dir = out_dir / "smoke"
    smoke_data_yaml = _make_smoke_dataset(dataset_dir, smoke_dir / "dataset", p["smoke_max_images"])

    smoke_elapsed = _run_training(
        data_yaml_path=smoke_data_yaml,
        base_weights=p["base_weights"],
        imgsz=p["smoke_imgsz"],
        epochs=p["smoke_epochs"],
        batch=min(2, p["smoke_max_images"]),
        augmentation=p["augmentation"],
        seed=config.seed,
        out_dir=smoke_dir,
        run_name="smoke",
        device=device,
    )
    print(f"smoke test completed in {smoke_elapsed:.1f}s ({p['smoke_epochs']} epoch(s))")

    log_path = out_dir / "train.log"
    cmd = [sys.executable, str(Path(__file__).resolve()), str(config_path), "--mode", "real"]
    with log_path.open("w") as log_file:
        subprocess.Popen(  # noqa: S603 - fixed, locally-defined command, not user input
            cmd, stdout=log_file, stderr=subprocess.STDOUT
        )

    # Rough estimate only: scales the smoke test's per-epoch wall time by the
    # configured epoch count. The smoke test deliberately uses far fewer
    # images and a smaller imgsz than the real run, so real per-epoch time
    # will typically be substantially longer than this suggests - this is an
    # order-of-magnitude estimate, not a calibrated prediction.
    smoke_per_epoch = smoke_elapsed / p["smoke_epochs"]
    rough_estimate_s = smoke_per_epoch * p["epochs"]
    print(f"launched real training: {' '.join(cmd)}")
    print(f"logging to: {log_path}")
    print(
        f"rough duration estimate: ~{rough_estimate_s / 60:.1f} min for {p['epochs']} epochs "
        "(smoke-test-scaled only - real per-epoch time is normally much higher, since the "
        "smoke test uses far fewer images and a smaller imgsz)"
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    real_mode = "--mode" in args and "real" in args
    resume_worker_mode = "--mode" in args and "resume" in args
    launch_resume_mode = "--launch-resume" in args
    config_args = [
        a for a in args if a not in ("--mode", "real", "resume", "--launch-resume")
    ]
    config_path = Path(config_args[0]) if config_args else DEFAULT_CONFIG_PATH

    if real_mode or resume_worker_mode:
        import torch

        config = RunConfig.from_yaml(config_path)
        p = config.params
        out_dir = config.output_dir()
        device = "0" if torch.cuda.is_available() else "cpu"

        if resume_worker_mode:
            chain = _run_chain(out_dir)
            base_weights = str(chain[-1] / "weights" / "last.pt")
            completed = sum(_completed_epochs(run_dir / "results.csv") for run_dir in chain)
            epochs = max(p["epochs"] - completed, 1)
            run_name = _next_run_name(out_dir)
        else:
            base_weights = p["base_weights"]
            epochs = p["epochs"]
            run_name = "train"

        _run_training(
            data_yaml_path=Path(p["dataset_dir"]) / "data.yaml",
            base_weights=base_weights,
            imgsz=p["imgsz"],
            epochs=epochs,
            batch=p["batch"],
            augmentation=p["augmentation"],
            seed=config.seed,
            out_dir=out_dir,
            run_name=run_name,
            device=device,
        )
    elif launch_resume_mode:
        launch_resume(config_path)
    else:
        main(config_path)
