# CLAUDE.md — Standing rules for MARLIN

MARLIN is a SAR-AIS Fusion Framework for Maritime Vessel Detection, Association and Anomaly
Intelligence. These rules govern every change made to this repository.

## Environment

- Python 3.14. Use `uv` if available, otherwise a standard `venv`.
- `src/` layout. Package name: `marlin`.
- Dependencies and tool config live in `pyproject.toml`.
- `ruff` (lint) and `pytest` (tests) are configured in `pyproject.toml`.

## Repository layout

```
src/marlin/
  data/       dataset loading, official xView3 split handling
  sar/        module A — SAR vessel detection
  ais/        module B — AIS processing and interpolation
  fusion/     module C — association engine (PRIMARY CONTRIBUTION)
  anomaly/    module D — anomaly intelligence / review-priority scoring
  eval/       metrics and evaluation harnesses
  viz/        maps and plotting
  pipeline/   end-to-end run orchestration
configs/      YAML experiment configs (one per experiment)
scripts/      CLI entry points
tests/        test suite, mirrors src/marlin/ structure
notebooks/    exploratory notebooks (not production code)
reports/      written reports, built from real run outputs only
data/         raw/processed data — gitignored, never committed
outputs/      per-run outputs — gitignored, never committed
```

## Module roles

- **A — SAR detection**: finds vessel candidates in SAR imagery.
- **B — AIS processing**: cleans, interpolates, and indexes AIS broadcast tracks.
- **C — Association engine (primary contribution)**: matches SAR detections to AIS tracks
  in space and time. This is the module the project exists to build and evaluate.
- **D — Anomaly intelligence**: scores AIS-unmatched observations and behavioral anomalies
  for human review priority — never a verdict.

## Experiment discipline

- Every experiment is driven by a YAML config in `configs/` and a fixed random seed.
- Results are written to `outputs/<run_id>/` as JSON/CSV, together with a copy of the
  config that produced them. A run's outputs must be reproducible from its config alone.
- Preserve the official xView3 train/validation/test split exactly as published.
  Never construct a custom split. Never tune hyperparameters, thresholds, or model
  selection decisions on the test set — it is held out for final reporting only.

## Terminology (strict)

- Never call an unmatched SAR detection a **"dark vessel."** Use **"AIS-unmatched
  observation."** Every AIS-unmatched observation carries an `unmatched_reason`
  hypothesis, one of: `association_failure`, `non_vessel`, `no_ais_available`,
  `uncertain`.
- An anomaly score means **"deserves review."** It never means "illegal activity," and
  no code, log, report, or docstring should imply otherwise.
- AIS interpolation must always record the interpolation `method` and its `uncertainty`.
  Never present an interpolated point as if it were ground truth.

## Code style

- Shared schemas (detections, tracks, associations, anomaly records, run configs) are
  `dataclasses` or `pydantic` models — never bare dicts passed across module boundaries.
- Type hints everywhere, including on private helpers.
- Prefer small, pure functions. Side effects (I/O, randomness) live at the edges.
- Every non-trivial function has a test. Trivial here means: no branching, no numeric
  computation, no external data dependency.

## Scientific honesty

- Hypotheses are tested, not assumed. State the hypothesis before running the
  experiment that tests it.
- Report negative results honestly, in PROGRESS.md and in reports/. A result that
  contradicts an earlier assumption is not hidden or minimized.
- Never fabricate a metric. Every number that appears in a report, docstring, or commit
  message must trace back to a real file under `outputs/` from an actual run.

## PROGRESS.md

- Keep a running `PROGRESS.md` at the repo root: what is done, what's next, open
  issues, and decisions made (with the reasoning, not just the outcome).
- Update it at the end of every task, before considering the task finished.

## Definition of done

Before declaring any task done:

1. Run `ruff check .` — must be clean (or newly-introduced issues explicitly justified).
2. Run `pytest` — must pass.
3. State the exact command to verify the change (e.g. `pytest tests/fusion/test_matcher.py -v`).
4. Update `PROGRESS.md`.
