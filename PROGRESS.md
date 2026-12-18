# PROGRESS

Running log for MARLIN. Updated at the end of every task.

## Checklist

- [ ] **P1 — Data**: repo/config scaffolding done; xView3 split loader not yet implemented
- [ ] **P2 — Detector**: SAR vessel detection (module A)
- [ ] **P3 — AIS**: AIS loading and processing (module B)
- [ ] **P4 — Normalization**: shared schemas, coordinate/time normalization across SAR and AIS
      (`RunConfig` done; detection/track/association/anomaly schemas not yet started)
- [ ] **P5 — Simulator**: synthetic AIS/SAR scenario generator for controlled association tests
- [ ] **P6 — Association**: SAR-AIS association engine (module C, primary contribution)
- [ ] **P7 — Ablations**: association engine ablation studies
- [ ] **P8 — Anomaly**: anomaly / review-priority scoring (module D)
- [ ] **P9 — Map/Pipeline**: end-to-end pipeline orchestration and map visualization
- [ ] **P10 — Report**: final written report, built only from real `outputs/` runs

## Done

- Repo initialized (`git init`), `.gitignore` covering `data/`, `outputs/`, weights, venvs.
- `src/marlin/` package skeleton created with submodules: `data`, `sar`, `ais`, `fusion`,
  `anomaly`, `eval`, `viz`, `pipeline`. Each has an `__init__.py`, currently empty.
- `tests/` directory created (mirrors `src/marlin/` as modules are implemented).
- `configs/`, `scripts/`, `notebooks/`, `reports/` created (tracked, currently empty
  except `.gitkeep`). `data/` and `outputs/` created but gitignored.
- `pyproject.toml`: package metadata, runtime deps (numpy, pandas, scipy, scikit-learn,
  pydantic, pyyaml, tqdm, geopandas, shapely, pyproj, movingpandas, rasterio,
  matplotlib, folium), dev deps (pytest, ruff), ruff config (line-length 100, py311
  target, E/F/I/UP/B/SIM rule sets), pytest config (`testpaths = tests`,
  `pythonpath = src`).
- `CLAUDE.md`: standing engineering rules (layout, module roles, experiment discipline,
  terminology, code style, scientific-honesty rules, definition of done).
- `README.md`: project stub with setup/test/lint instructions and layout overview.
- `Makefile`: `setup`, `test`, `lint` targets.
- Python virtual environment created at `.venv/` and dev dependencies installed.
  Verified clean: `ruff check .` passes, `pytest` passes (package import smoke test).
- `src/marlin/pipeline/config.py`: `RunConfig` (pydantic) — the shared schema for a
  YAML-driven, seeded experiment run, with `from_yaml()` and `output_dir()`. Tested in
  `tests/test_config.py` (round-trip load, output-dir derivation, validation failure
  on a missing required field).
- `configs/example.yaml`: a minimal example config matching `RunConfig`.

## Open issues / decisions

- **Python version — resolved**: originally targeted 3.11, but only 3.14 was available
  on this machine (no 3.11 interpreter; installing `uv` via its installer script was
  blocked by this environment's safety policy). Confirmed with the user that 3.14 is
  acceptable. `CLAUDE.md`, `pyproject.toml` (`requires-python`, ruff `target-version`)
  updated to target 3.14. The `.venv/` already built on 3.14 needs no changes.
- `uv` is still not installed in this environment for the reason above; `venv` + `pip`
  remains the working setup path. Revisit if `uv`-specific tooling becomes necessary.
- No xView3 data has been downloaded yet; P1's data-loading code and split handling are
  not yet implemented beyond the directory skeleton — only scaffolding is checked off.

## Next

- Implement `src/marlin/data/` xView3 split loader (official split only) — completes P1.
- Define remaining shared schemas (`SARDetection`, `AISMessage`, `AISTrack`,
  `AssociationResult`, `AnomalyRecord`) as pydantic/dataclass models — continues P4.
