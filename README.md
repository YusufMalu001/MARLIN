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

## Important terminology

This project never calls an unmatched SAR detection a "dark vessel." The correct term is **AIS-unmatched observation**, always carrying an `unmatched_reason` hypothesis. An anomaly score means "deserves review," not "illegal activity." See [CLAUDE.md](CLAUDE.md) for the full rationale.
