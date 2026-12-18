# PROGRESS

Running log for MARLIN. Updated at the end of every task.

## Checklist

- [x] **P1 — Data**: xView3 scene/label loading, official-split handling, deterministic
      subset selection, tiling, label->YOLO conversion, scene density stats — all built
      and tested against a synthetic scene generator (no real xView3 data on this
      machine yet; see Open issues)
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
- **`marlin.data` (xView3-SAR data layer, P1)** — built and tested entirely against
  `marlin.data.synthetic` (no real xView3 data on this machine; see Open issues):
  - `schemas.py`: `CHANNEL_FILES` mapping, `SubsetConfig`, `YoloConversionConfig`,
    `SceneDensity` (pydantic).
  - `synthetic.py`: `generate_synthetic_scene()` — writes a scene directory with the
    real xView3 channel-file layout (VV/VH/bathymetry/wind/owiMask GeoTIFFs, square
    pixels, a projected CRS) plus a matching labels DataFrame; seeded/deterministic.
  - `scene.py`: `XView3Scene` — opens a scene (reads geo-metadata from the VV channel
    only), lazy per-window reads (`read_window`, never loads a whole scene), best-effort
    acquisition-date parsing from the scene_id, `pixel_to_lonlat`/`lonlat_to_pixel` via
    `pyproj`, `pixel_size_m` (requires a projected CRS).
  - `labels.py`: `load_official_labels()` reads whichever of `train.csv` /
    `validation.csv` / `test.csv` are present under a labels root, tags each row's
    `split` by *which file it came from* (never inferred), and
    `assert_split_integrity()` raises if any `scene_id` ends up in more than one split.
  - `splits.py`: `select_subset()` — seeded, deterministic pick of N scene_ids per
    official split, split at the per-split median detection count into sparse/dense
    halves and sampling from both; `write_subset_yaml`/`read_subset_yaml` for
    `configs/subset.yaml`.
  - `tiling.py`: `generate_tile_grid()` — sliding-window tiles, overlap configurable,
    uniform tile size (last row/column pulled back to stay in-bounds rather than
    shrunk); tile<->scene<->lon/lat coordinate mapping; `normalize_db()` (clip + rescale
    to [0, 1]); `tile_valid_mask()` from the land/ice/no-data `owi_mask` channel
    (**assumption flagged in-module**: 0 = valid ocean, needs checking against a real
    scene's actual mask encoding).
  - `yolo.py`: `convert_tile_labels()` — xView3 labels are points, so a box is
    synthesized (from `vessel_length_m` when available and configured, else a fixed
    fallback size); `is_fishing`/`vessel_length_m`/`confidence`/a `weight` column go to
    a parquet sidecar (`write_tile_yolo`) since YOLO's own line format can't carry them;
    low-confidence labels can be dropped or kept-but-down-weighted (configurable).
  - `density.py`: `compute_scene_density()` (vessels per 1000 km², counting only
    `is_vessel == True` — never ambiguous/unknown rows, per CLAUDE.md), `tag_density()`
    (sparse/dense relative to the median across a given scene list), `write_scene_stats()`
    → `outputs/data/scene_stats.csv`.
  - Tests: 49 passing, including a full pipeline integration test (synthetic scenes ->
    labels -> subset -> tiling -> YOLO -> density, end to end) and explicit checks for
    tiling coordinate round-trips and split integrity (no scene in two splits).
- `scripts/download_xview3_subset.md`: manual (not automated) procedure for registering
  and downloading a small, hand-picked set of real scenes — written with explicit
  caveats to verify URLs/bucket names against the current official source, since this
  doc may go stale.
- `pyproject.toml`: added `pyarrow` (needed for the YOLO sidecar's parquet output).

## Open issues / decisions

- **Python version — resolved**: originally targeted 3.11, but only 3.14 was available
  on this machine (no 3.11 interpreter; installing `uv` via its installer script was
  blocked by this environment's safety policy). Confirmed with the user that 3.14 is
  acceptable. `CLAUDE.md`, `pyproject.toml` (`requires-python`, ruff `target-version`)
  updated to target 3.14. The `.venv/` already built on 3.14 needs no changes.
- `uv` is still not installed in this environment for the reason above; `venv` + `pip`
  remains the working setup path. Revisit if `uv`-specific tooling becomes necessary.
- **No real xView3 data on this machine.** All of P1 (`marlin.data`) is implemented and
  tested only against `marlin.data.synthetic`. Real-data risks to revisit once scenes
  are downloaded (see `scripts/download_xview3_subset.md`):
  - `owiMask` land/ice/no-data encoding is *assumed* (0 = valid ocean) in
    `tiling.tile_valid_mask` / `OWI_MASK_VALID_VALUE` — confirm against the actual data
    card / a real file's value distribution.
  - Real label CSVs may have extra/differently-named columns, missing values in
    `vessel_length_m`/`confidence`, or a `split` column that disagrees with which file
    a row is in — `load_official_labels` currently trusts the filename only.
  - Scene-ID acquisition-date parsing (`scene.py`'s regex) is a guess at the common
    xView3 ID pattern; unverified against real IDs from RCM/RS2/S1 sensors.
  - YOLO box sizing from `vessel_length_m` assumes square pixels and a fixed
    length-to-box mapping; not validated against any real detector's expectations.
- `uv` is still not installed in this environment for the reason given above; `venv` +
  `pip` remains the working setup path. Revisit if `uv`-specific tooling becomes
  necessary.

## Next

- Download a small real subset per `scripts/download_xview3_subset.md` and re-run
  `marlin.data` against it — confirms or corrects the assumptions listed above.
- Define remaining shared schemas (`SARDetection`, `AISMessage`, `AISTrack`,
  `AssociationResult`, `AnomalyRecord`) as pydantic/dataclass models — continues P4.
- Start P2 (SAR vessel detector) or P3 (AIS processing), whichever the user wants first.
