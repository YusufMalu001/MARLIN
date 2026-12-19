# MARLIN

**M**aritime **A**ssociation, **R**econnaissance and **L**ogic for **I**ntelligence from **N**etworked sensors.

A research-grade, reproducible SAR-AIS fusion framework for maritime vessel detection, association, and anomaly intelligence, built on the xView3 dataset.

## What this is

MARLIN fuses Synthetic Aperture Radar (SAR) vessel detections with Automatic Identification System (AIS) tracks to:

- Detect vessels in SAR imagery (module A)
- Process and interpolate AIS tracks with explicit uncertainty (module B)
- Associate SAR detections with AIS tracks — the primary contribution (module C)
- Score AIS-unmatched observations for review priority (module D)

See [CLAUDE.md](CLAUDE.md) for the project's standing engineering rules and [PROGRESS.md](PROGRESS.md) for current status.

## Setup

```bash
make setup
```

## Testing

```bash
make test
```

## Linting

```bash
make lint
```

## Layout

```
src/marlin/
  data/       dataset loading, xView3 split handling
  sar/        SAR vessel detection (module A)
  ais/        AIS processing and interpolation (module B)
  fusion/     SAR-AIS association engine (module C, primary contribution)
  anomaly/    anomaly scoring / AIS-unmatched observation intelligence (module D)
  eval/       metrics and evaluation harnesses
  viz/        maps and plotting
  pipeline/   end-to-end run orchestration
configs/      YAML experiment configs
scripts/      CLI entry points
tests/        test suite
notebooks/    exploratory notebooks
reports/      written reports
data/         raw/processed data (gitignored)
outputs/      run outputs: <run_id>/{metrics.json, config.yaml, ...} (gitignored)
```

## Reproduce

Every number in [reports/MARLIN_report.md](reports/MARLIN_report.md) traces to a real file under `outputs/`, produced by one of the commands below. `make reproduce` runs the fast path (data already downloaded, detector already trained); see each step's own comment for what it depends on.

1. **Data**: follow [scripts/download_xview3_subset.md](scripts/download_xview3_subset.md) to populate `data/` with the official xView3 tiny-set split (5 train, 2 validation, held-out test scenes) — a one-time, manual step, not scripted (it fetches from an external source).
2. **Train the detector** (slow — hours, CPU-only; not part of `make reproduce`):
   ```bash
   .venv/bin/python scripts/train_detector.py configs/detector_yolo.yaml
   ```
3. **Calibrate the association engine** (Method 3's cost weights, on real TRAIN/VALIDATION scenes, simulated AIS):
   ```bash
   .venv/bin/python scripts/calibrate_fusion_weights.py configs/calibrate_fusion_weights.yaml
   ```
4. **Association ablations A1-A4** (real TEST scenes, simulated AIS):
   ```bash
   .venv/bin/python scripts/run_ablations.py configs/run_ablations.yaml
   ```
5. **Anomaly evaluation** (synthetic injected anomalies over real TRAIN-scene vessel positions):
   ```bash
   .venv/bin/python scripts/run_anomaly_eval.py configs/run_anomaly_eval.yaml
   ```
6. **Real-detector evaluation** (needs step 2's trained weights):
   ```bash
   .venv/bin/python scripts/evaluate_detector.py configs/detector_yolo.yaml <path to best.pt>
   ```
7. **Real-detection ablation re-run** (A1/A3 against the real detector's real output; needs step 2's weights — see `configs/run_real_detection_ablations.yaml`'s `weights_path_pt`):
   ```bash
   .venv/bin/python scripts/run_real_detection_ablations.py configs/run_real_detection_ablations.yaml
   ```
8. **End-to-end pipeline demo** (fully simulated scenario; opens `map.html`):
   ```bash
   .venv/bin/marlin demo --out outputs/demo_dense_hard
   ```

## Important terminology

This project never calls an unmatched SAR detection a "dark vessel." The correct term is **AIS-unmatched observation**, always carrying an `unmatched_reason` hypothesis. An anomaly score means "deserves review," not "illegal activity." See [CLAUDE.md](CLAUDE.md) for the full rationale.
