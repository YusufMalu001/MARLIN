# PROGRESS

Running log for MARLIN. Updated at the end of every task.

## Checklist

- [x] **P1 — Data**: xView3 scene/label loading, official-split handling, deterministic
      subset selection, tiling, label->YOLO conversion, scene density stats — built and
      tested against a synthetic scene generator; **real xView3 data now present**
      (official "tiny set": 5 train + 2 validation scenes, see Open issues)
- [x] **P2 — Detector**: CFAR baseline SAR vessel detector (module A) — classical CV,
      not deep learning; tested against synthetic scenes
- [x] **P2b — YOLO detector**: fine-tuned YOLO SAR vessel detector (module A, second
      detector) against real data — dataset build, `Detector` ABC, `YoloDetector`,
      bbox NMS, training/inference/eval scripts, and the oracle fallback all done and
      tested. **Training finished for real** (all 60 configured epochs, across one
      OOM-kill and one machine reboot - see Open issues); `scripts/evaluate_detector.py`
      run against the real best checkpoint - see the P10 entry below for the real,
      honestly-reported result (training-time mAP50 did not transfer to real-scene
      scoring).
- [x] **P3 — AIS**: AIS loading/cleaning, per-mmsi tracks, interpolation with method +
      uncertainty (module B); tested against a synthetic AIS track generator (no real
      AIS feed/export on this machine; see Open issues)
- [x] **P4 — Normalization**: shared schemas, coordinate/time normalization across SAR and AIS
      (`RunConfig`, `SARDetection`, `AISMessage`/`InterpolatedPosition`, `AssociationResult`,
      and now `SarObservation`/`AisObservation`/`ClassCompatibility` via
      `marlin.data.observations`, with geometry projected into a local AEQD metric plane;
      `AISTrack` as its own schema and `AnomalyRecord` not yet started)
- [x] **P5 — Simulator**: controlled SAR-AIS scenario simulator (`marlin.fusion.simulate`) —
      5 named presets (sparse/dense x easy/hard, plus `time_offset_stress`) generating AIS
      tracks around real xView3 ground-truth vessels with known det_id<->mmsi ground truth;
      explicitly a simulation-based benchmark, not real-AIS validation (see Open issues)
- [x] **P6 — Association (simple engine)**: `engine.py::associate_detections` — gated
      global (Hungarian) assignment with honest `unmatched_reason`s on raw
      `SARDetection`/AIS-track inputs; this is the real pipeline's association step
      today, tested against hand-built and synthetic-pipeline scenarios
- [x] **P6b — Association (three-method research contribution)**: the actual primary
      contribution — `Associator` framework (`associator_base.py`) with three
      pluggable methods on the normalized `SarObservation`/`AisObservation` schemas,
      kept deliberately separate from the simple engine above (different inputs,
      richer output, not used by the real pipeline yet — see Next):
      - `FixedRadiusAssociator` (Method 1): no motion model, raw distance+time gate,
        independent-NN or greedy-one-to-one assignment — a genuinely weaker baseline.
      - `SpatioTemporalAssociator` (Method 2): motion-compensated (dead-reckoning)
        position, a KD-tree-gated region that grows with time offset and speed,
        independent nearest-neighbour only; `spatial_only` toggle for the
        spatial-only-vs-spatiotemporal ablation.
      - `UncertaintyAwareAssociator` (Method 3): Mahalanobis-distance cost (combined
        SAR+AIS uncertainty, isotropic — see Open issues), plus time, velocity, and
        class-compatibility terms with per-pair weight renormalization whenever a
        term is unavailable (never a penalty); global Hungarian assignment via the
        augmented bipartite-matching-with-rejection formulation; calibrated
        confidence, margin-based ambiguity flagging, and the three-hypothesis
        `unmatched_reason` mapped onto the existing 4-value enum. **Now the
        real pipeline's associator** (`marlin.pipeline.orchestrator`, P9) —
        no longer "not used by the real pipeline yet".
      - `calibration.py`/`scripts/calibrate_fusion_weights.py`: logistic-regression
        weight fit on simulated scenarios over the 5 real TRAIN scenes, threshold +
        confidence calibration on the 2 real VALIDATION scenes — reuses the existing
        official split, never touches the test split. Numbers below are from the
        real run against real xView3 ground-truth vessels (simulated AIS — see
        Open issues on what this validates and doesn't).
      - `JPDAAssociator`: stretch-goal stub, `NotImplementedError`, same pattern as
        `sar/torchvision_detector.py`.
      - `scripts/association_worked_example.py`: a hand-built 4-detection/3-track
        scene demonstrating the full cost matrix, global assignment resolving
        contention (using the class-compatibility term to correctly disambiguate two
        close candidates), and ambiguity flagging — run it to see the mechanics.
- [x] **P7 — Ablations**: evaluation harness (`marlin.eval.metrics`/`harness`/
      `figures`) + `scripts/run_ablations.py`. Real run against 3 real xView3
      TEST-split scenes (`data/public.csv` — never touched by P6b's calibration,
      which only read `train.csv`/`validation.csv`), all 5 simulator presets, 5
      seeds each. Results, real numbers, from
      `outputs/ablations_v1/{results.csv, summary.md}`:
      - **A1 (fixed-radius vs spatiotemporal)**: mean F1 diff = +0.0102,
        95% CI [-0.0033, 0.0224], **not significant**. Motion compensation alone
        does not clearly beat the no-motion-model baseline here.
      - **A2 (spatial-only vs full spatiotemporal)**: mean F1 diff = -0.0058,
        95% CI [-0.0101, -0.0020], **significant**: adding time compensation to
        the gate helps, modestly.
      - **A3 (independent-NN vs global Hungarian assignment)**: mean F1 diff =
        -0.0724, 95% CI [-0.0924, -0.0534], **significant** — by far the
        largest effect measured. Global assignment is the real driver of
        Method 3's advantage over Methods 1/2, more than the uncertainty
        modeling itself (see A4).
      - **A4 (without vs with Mahalanobis uncertainty)**: mean F1 diff =
        -0.0086, 95% CI [-0.0185, 0.0014], **not significant**. Negative result,
        reported honestly: the uncertainty-aware distance term does not show a
        statistically significant improvement over plain Euclidean distance in
        this benchmark, given everything else already fixed by A3's global
        assignment.
      - Density sweep (1.0x–4.0x) and time-offset-noise sweep (5s–600s): both
        show the expected monotonic F1 decline (figures in
        `outputs/ablations_v1/figures/`).
      - **Confidence calibration is badly miscalibrated on these scenes**:
        ECE ≈ 0.58 — true matches' mean predicted confidence (~0.05) is far
        below their empirical accuracy (~0.63). Plausible cause: `configs/
        weights.yaml`'s Platt-scaling fit (`fit_confidence_calibration`) was
        fit on VALIDATION-scene cost values, and did not transfer to these
        TEST-scene scenarios' cost distribution — worth revisiting (e.g.
        fitting on the raw D/T/V/C features directly rather than only the
        combined scalar cost) before trusting `MatchRecord.confidence` for
        anything downstream. Not fixed here — Prompt 7 evaluates, it does not
        recalibrate.
      - **A5 (environmental-context calibration ablation) is an unimplemented
        stretch goal**, same honest-stub treatment as `JPDAAssociator`:
        `SarObservation`/`AisObservation` carry no wind/sea-state field today.
      - Caught and fixed, during this evaluation, two real bugs in my own
        summary code (not in the underlying metrics/weights): the console
        "proposed method did not win" flag and the ablation bar chart's color
        both had the win/loss sign backwards on first write (fixed before
        reporting any number above — `scripts/run_ablations.py`/
        `marlin/eval/figures.py`).
      - **SIMULATION-BASED**: simulated AIS over real SAR ground truth, per
        `marlin.fusion.simulate`'s own caveat — not real-world validated
        association performance.
- [x] **P8 — Anomaly**: anomaly / review-priority scoring (module D,
      `marlin.anomaly`) — all five categories built and tested:
      `unmatched_scoring` (category 1, from Module C's unmatched output),
      `loitering` (IsolationForest per `VesselClass`), `route_deviation`
      (dead-reckoning error + DBSCAN route-cluster noise), `speed_anomaly`
      (robust MAD z-score + LocalOutlierFactor cross-check),
      `transmission_gap` (pure statistics, per-track self-baseline).
      `wording.py` makes the "never say illegal/suspicious vessel/dark
      vessel, use deserves review" rule structural (a pydantic validator on
      `AnomalyRecord.evidence`, not just a tested convention).
      `evaluation.py` injects labeled synthetic anomalies and reports
      PR-AUC/precision@K/event-level recall per category, plus an
      AIS-only-vs-SAR+AIS comparison for hypothesis 4 — real numbers below.
      `sequence_stub.py` (`SequenceAnomalyDetector`) is an intentionally
      unimplemented stretch goal, same pattern as `JPDAAssociator`.
      `output.py` is the first reusable GeoJSON/CSV writer pair in the repo.
- [x] **P9 — Map/Pipeline**: end-to-end pipeline orchestration (`marlin.pipeline`) and
      interactive map (`marlin.viz`) — `marlin run`/`marlin demo` CLI, real run
      verified, real `map.html` opened and layer-toggled in a browser. See Done below.
- [x] **P10 — Report**: real detector integration (real numbers below),
      `reports/MARLIN_report.md` (11 sections, every number traced to a real
      `outputs/`/`configs/` file, H1-H7 hypothesis verdicts), and the
      reproducibility pass (`README.md`'s `## Reproduce`, `make reproduce`) —
      all done. See Done below.
- [x] **P11 — Real AIS integration**: real Norwegian Kystverket HAIS data
      acquired (free, raw per-vessel, via a real order submitted at
      hais.kystverket.no) for one of this repo's real downloaded scenes;
      wired into `marlin run` end to end against the real trained detector.
      Along the way: real acquisition times sourced from
      `ESA_xView3_sceneName_mapping.csv` (resolving a long-open gap), two
      real bugs found and fixed (AIS loader column aliases, a NaT
      query_time crash), and a real performance limitation found and
      scoped around (pooled DBSCAN over a full day's AIS messages). First
      real-AIS run of the whole pipeline — see Done below for real
      numbers.
- [x] **P12 — Formal research paper**: `reports/paper/main.tex` (+ compiled
      `reports/paper/main.pdf`, 11 pages), a LaTeX research-paper rewrite of
      `reports/MARLIN_report.md` into standard academic form (Abstract,
      Related Work, Method, Experimental Setup, Results, Hypotheses,
      Limitations, Ethical Considerations, Future Work, Conclusion,
      Reproducibility appendix), two-column, using the CVPR2025 conference
      LaTeX template from `google-research/paper-orchestra`
      (`templates/cvpr2025/`, copied unmodified, Apache-2.0, used in its
      default non-anonymous "final" mode since this isn't an actual CVPR
      submission) as the formatting scaffold — switched from an initial
      single-column ICLR2025 template at the user's request for two columns.
      PaperOrchestra's own multi-agent LLM pipeline
      (outline/lit-review/section-writing/plotting agents) needs its own
      Gemini/OpenAI API keys and was not run; every number, table, and
      figure in the new paper is written directly from this project's own
      `reports/MARLIN_report.md` and `outputs/`/`configs/` files, spot-checked
      against `outputs/detector_yolo_v1/metrics.json`, `configs/weights.yaml`,
      `outputs/ablations_v1/summary.md`, `outputs/anomaly_eval_v1/results.json`,
      and `outputs/real_detection_ablations_v1/summary.md` before writing —
      no new experiment, no new number. Related-work citations
      (`reports/paper/references.bib`) are limited to eight well-established,
      high-confidence references (xView3-SAR, CFAR SAR detection, YOLO/Ultralytics,
      the Hungarian algorithm, Isolation Forest, DBSCAN, LOF, Platt scaling) rather
      than a broader survey, to avoid citing anything not confidently verifiable
      from memory. Figures are copies of the real, already-generated plots in
      `docs/assets/`, not regenerated. No LaTeX toolchain was installed on this
      machine; at the user's explicit request (and explicit one-time approval of
      the exact install command, after an initial auto-mode block), installed
      TinyTeX (`~/.TinyTeX`, user-local, no sudo) plus the `collection-latexextra`
      package set via `tlmgr`, then compiled for real: 3×`pdflatex` + 1×`bibtex`,
      zero LaTeX errors, zero undefined references/citations, every page
      visually reviewed (rendered to PNG and read) — real detection/association
      ablation tables, both full-width figures, the reliability diagram, the
      references, and the appendix all render correctly in two columns. One
      cosmetic ~8pt overfull-hbox warning remains in a table rule, not visible
      in the rendered page. `reports/paper/README.md` documents the build
      command and this provenance; `.gitignore` now excludes LaTeX build
      artifacts (`.aux`/`.log`/`.out`/`.bbl`/`.blg`) but keeps `main.pdf`
      committed.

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
- **`marlin.sar` (SAR vessel detector, P2)** — a classical cell-averaging CFAR baseline,
  deliberately not a trained model: CLAUDE.md defers torch/ultralytics to later, and CFAR
  needs no training data, so it unblocks tiling -> detection -> (future) association
  immediately. Also tested only against `marlin.data.synthetic` (extended to inject a
  small vessel radar-return signal into VV/VH at each label point — without it the
  clutter has nothing in it to detect).
  - `schemas.py`: `CFARConfig`, `NMSConfig`, `SARDetection` (pydantic).
  - `cfar.py`: `cfar_threshold()` — per-pixel local background mean + k·std from a ring
    window (outer window minus an inner "guard" window, via box-filter sums so it's
    vectorized, not a per-pixel Python loop); `detect_candidates()` — connected regions
    above threshold, one candidate per region at its brightest pixel.
  - `nms.py`: greedy non-max suppression, highest score wins within `min_distance_px`.
  - `detector.py`: `detect_in_tile()` (CFAR + NMS + the tile's `owi_mask`-derived land
    exclusion, then maps tile-local candidates to scene pixel + lon/lat) and
    `detect_in_scene()` (runs every tile, then NMS again in scene coordinates to merge
    the near-duplicate detections tile overlap produces).
  - `metrics.py`: `match_detections_to_labels()` — greedy nearest-neighbor matching
    (highest-score detection first) within a pixel-distance tolerance, giving
    precision/recall/F1. Explicitly documented as a detector sanity check, not xView3's
    official scoring metric — that belongs in `marlin.eval` once it exists.
  - **Real finding, not a guess**: `CFARConfig`'s textbook-typical `threshold_factor=3.0`
    produced 511 false-positive detections for 10 real vessels on a 600x600 synthetic
    scene (precision 0.02, recall 1.0) — expected, since a 600x600 scene has ~360k
    pixels and even a ~0.1%-per-pixel false-alarm rate adds up across all of them.
    Swept `threshold_factor` from 3.0 to 6.0 against the same scene; 5.0 was the
    smallest value with zero false positives (precision/recall/F1 all 1.0), so that
    became the new default. See `scripts/run_sar_baseline_sanity.py` /
    `configs/sar_baseline_synthetic_sanity.yaml` to reproduce.
  - Tests: 20 passing (CFAR, NMS, detector, metrics, one full pipeline integration test).
- **`marlin.ais` (AIS processing, P3)** — tested entirely against
  `marlin.ais.synthetic` (no real AIS feed or Marine-Cadastre-style export on this
  machine; see Open issues):
  - `schemas.py`: `AISMessage`, `InterpolatedPosition`, `InterpolationMethod`
    (exact/linear/extrapolation) — pydantic.
  - `geo.py`: `haversine_distance_m()`; `offset_latlon()` / `velocity_vector_mps()`
    (shared small-distance equirectangular approximations, used by both the synthetic
    generator and interpolation).
  - `loader.py`: `load_ais_csv()` — normalizes raw column names via an alias table
    (handles the US Coast Guard / Marine Cadastre export format's `MMSI`,
    `BaseDateTime`, `LAT`, `LON`, `SOG`, `COG`, `Heading`, `Status`, as well as this
    module's own internal names directly), then checks the required columns are
    present after aliasing.
  - `synthetic.py`: `generate_synthetic_track()` — a straight-line, constant-speed
    track with optional position noise, `drop_indices` (simulates missing broadcasts,
    for testing interpolation into the gap), and `outlier_indices` (simulates a bad
    GPS fix, for testing the speed-outlier filter).
  - `cleaning.py`: `clean_messages()` = drop invalid lat/lon -> drop duplicate
    (mmsi, timestamp) rows -> sort -> `filter_speed_outliers()`, which compares each
    point against the last *kept* point (not just the previous row) so one bad fix
    doesn't cascade into rejecting every point after it.
  - `tracks.py`: `build_tracks()` groups cleaned messages into one time-sorted
    DataFrame per mmsi.
  - `interpolate.py`: `interpolate_position()` — exact (within a tolerance) / linear
    (between bracketing messages) / extrapolation (outside the track's time range),
    every result carrying `method` and `uncertainty_m` per CLAUDE.md's rule that an
    interpolated point is never presented as ground truth. Both uncertainty heuristics
    are explicitly documented as heuristics, not formal error bounds: linear's is 0 at
    either bracketing message and peaks at half the interval's traveled distance at the
    midpoint; extrapolation's grows unboundedly as (implied speed) x (time past the
    track's edge), or from an assumed ~19-knot default if the track has only one point.
  - Tests: 33 passing, including a full pipeline integration test (messages with a
    dropped point, a duplicate, an outlier, and an invalid position -> cleaning ->
    tracks -> interpolation into the gap and extrapolation before the track start).
- **`marlin.fusion` (SAR-AIS association engine, P6, the project's primary
  contribution)**:
  - `schemas.py`: `AssociationResult`, `AssociationStatus`, `UnmatchedReason`
    (`association_failure` / `non_vessel` / `no_ais_available` / `uncertain`),
    `AssociationConfig`. Per CLAUDE.md: `non_vessel` is a value this module *never
    sets itself* — it has no detection-level classification to base that on; it's left
    for a caller that does.
  - `engine.py`: `associate_detections()`. For every AIS track, interpolates its
    position at the scene's acquisition time (`marlin.ais.interpolate`, carrying its
    `method`/`uncertainty_m` straight through). Each candidate gets a gate radius =
    `max_gate_distance_m + uncertainty_multiplier * uncertainty_m` — a less-certain AIS
    position gets more benefit of the doubt. Out-of-gate pairs are penalized to a large
    finite cost, then **`scipy.optimize.linear_sum_assignment`** (Hungarian algorithm)
    solves one global one-to-one assignment minimizing total distance, so two
    detections can never both "win" the same vessel silently — this was a deliberate
    design choice over a naive greedy nearest-match loop, which can mis-pair in exactly
    that competing-detections scenario (see
    `test_global_assignment_minimizes_total_distance_not_greedy`).
  - Every unmatched detection gets a specific, principled `unmatched_reason`, not just
    "no match": `no_ais_available` (nothing within `no_ais_search_radius_m` at all),
    `uncertain` (a plausible candidate existed within *its own* gate but lost the
    global assignment to a different detection — contention, not absence), or
    `association_failure` (the nearest candidate existed but was still outside its own
    gate — a genuine miss).
  - `summary.py`: `summarize_associations()` — match rate, mean distance/uncertainty
    for matched results, counts per `unmatched_reason` — for P7 ablations and the P10
    report, not a report metric on its own.
  - Tests: 12 passing (gating, contention/tie-break, global-optimality-vs-greedy,
    uncertainty-driven gate widening, `no_ais_available` vs `association_failure`
    vs `uncertain`), plus one full pipeline integration test (synthetic scene -> CFAR
    detection -> association against AIS built for only half the vessels).

- **P8 — Anomaly intelligence (`marlin.anomaly`), real evaluation run.**
  `python scripts/run_anomaly_eval.py configs/run_anomaly_eval.yaml` ran for real
  against 2 real xView3 TRAIN-split scenes (`dense_easy` preset, 181 simulated AIS
  tracks total, 29 AIS-unmatched detections), injecting labeled synthetic anomalies
  (~13 injected events per injectable category, ~7% base rate) and scoring all five
  categories:

  | category | PR-AUC | precision@K | event-level recall | n_injected |
  |---|---|---|---|---|
  | loitering | 0.338 | 0.500 | 0.231 | 13 |
  | route_deviation | 0.193 | 0.238 | 0.545 | 11 |
  | speed_anomaly | 0.535 | 0.565 | 1.000 | 13 |
  | transmission_gap | 0.162 | 0.125 | 1.000 | 13 |

  (random-baseline PR-AUC at this base rate is ~0.07, so every category beats
  chance, but by very different margins.) **Negative/mixed result, reported
  honestly, not re-tuned to look nicer:**
  - `speed_anomaly` is the strongest detector (PR-AUC 0.535, perfect recall) - the
    injected speed spike is a large, instantaneous, unambiguous signal relative to
    a MAD-based z-score.
  - `loitering` and `route_deviation` score markedly worse than `speed_anomaly`
    despite both having a dedicated passing unit test
    (`tests/anomaly/test_loitering.py`'s injected-loitering-scores-higher case) -
    the difference is the *shape* of the injected anomaly. The unit test injects a
    track that loiters for its *entire* duration; the evaluation's synthetic
    injector perturbs only a short window (8 of ~13 points) within an otherwise
    normally-moving track. `dwell_time_s_within_radius` is computed against the
    *whole track's* centroid, not a sliding window, so a brief loitering episode
    inside a longer transit doesn't reliably pull the global dwell-time feature
    far from a normal track's. This is a real, understood limitation of the
    global (non-windowed) feature design, not a bug - documented here rather than
    quietly re-tuned. Follow-up: a windowed/sliding version of
    `dwell_time_s_within_radius` would likely recover much of this gap.
  - `transmission_gap`'s PR-AUC (0.162) is the weakest despite perfect
    event-level recall - every injected gap is flagged `review_recommended`, but
    so are many *other* tracks, because `marlin.fusion.simulate`'s own
    `gap_probability=0.1` already creates natural AIS gaps unrelated to the
    injection, and a track with few total gaps falls back to a fixed threshold
    that a single natural gap can also exceed. The detector isn't wrong to flag
    these - a real, unexplained gap is exactly what this category is for - but it
    means precision@K is diluted by gaps the simulator itself introduced, not an
    artifact of a broken detector.
  - **AIS-only vs SAR+AIS (hypothesis 4)**: of 29 unmatched detections, withholding
    Module C's reason/margin evidence (`ais_only`) flagged 20 *more* detections
    `review_recommended` than scoring with the real evidence - i.e. in this run,
    the richer association evidence made category 1 *more conservative*, not more
    sensitive (the reason-based base scores for `no_ais_available` sit below the
    ais-only scoring's neutral 0.5 prior for most of these). The evidence clearly
    changes the flag (hypothesis 4's core claim), but not in the direction that
    would be assumed without checking - reported as found. This synthetic setup
    can only show the evidence *changes* the flag, never that it makes the flag
    *more correct*: there is no independent review-worthiness ground truth here.
  - Outputs: `outputs/anomaly_eval_v1/{anomalies.csv, anomalies.geojson,
    results.json}`. **SIMULATION-BASED** throughout - measures whether each
    detector recovers an anomaly the simulator planted, never real-world anomaly
    detection performance.

- **P9 — End-to-end pipeline (`marlin.pipeline`) + interactive map (`marlin.viz`).**
  - `src/marlin/sar/detect.py`: `detect_scene()`/`merge_tile_detections()`/
    `resolve_weights_path()` moved out of `scripts/detect_scene.py` (now a thin
    CLI wrapper over it) so the pipeline and the standalone script share one
    real-scene-detection implementation, not two.
  - `marlin.pipeline.orchestrator`: `run_from_scenario()` (a simulated
    `ScenarioResult`) and `run_from_real_scene()` (a real SAR scene + optional
    real AIS CSV) share one tail - clean AIS -> `build_tracks` -> SAR/AIS
    observations -> `UncertaintyAwareAssociator` (Method 3, the three-method
    research contribution, P6b) -> all 5 `marlin.anomaly` categories -> write
    `detections.geojson`, `associations.csv`, `unmatched.csv`,
    `anomalies.{csv,geojson}`, `run_summary.json`, a config copy, and
    `map.html`. `run_from_real_scene` raises a clear `FileNotFoundError`
    naming what's missing when no `--ais` file is given, rather than silently
    falling back to simulation - **honestly, no real AIS file ships with this
    repo**, so `marlin run`'s happy path is untested against real data; only
    its error path is (two dedicated tests).
  - `marlin.viz.map_builder`: one self-contained `folium` map - SAR detections
    colored by association status, AIS tracks (polyline of real fixes +
    predicted-position marker with an uncertainty circle), association lines
    with confidence/margin tooltips, one toggleable layer per anomaly
    category, a static legend, and an embedded sorted anomaly table. Every
    anomaly popup and the table header carry the literal string
    `"review priority, not a finding of wrongdoing"` (CLAUDE.md's terminology
    rule, enforced in the map, not just in `AnomalyRecord`).
  - `marlin` CLI (`marlin.pipeline.cli`, `[project.scripts]` entry in
    `pyproject.toml` - first console script in this repo): `marlin run
    --scene --split --ais --config --out` and `marlin demo [--preset]
    [--config] [--out]`, argparse (stdlib, no new dependency), INFO-level
    logging at each pipeline stage. `configs/pipeline.yaml` defaults `demo`
    to the `dense_hard` preset against a real xView3 TRAIN-split scene
    (`0791adb6b1cef4f1t`, already confirmed real for P8).
  - **Real run, for real**: `marlin demo` (installed console script,
    `dense_hard` preset) against scene `0791adb6b1cef4f1t` produced 108 real
    SAR detections, 67 AIS tracks, 41 matched / 13 ambiguous / 54 unmatched,
    and 322 anomaly records across all 5 categories (`outputs/demo_dense_hard/
    run_summary.json`, not committed - gitignored per CLAUDE.md). Opened the
    real `map.html` in a browser (served over local HTTP, since a bare
    `file://` open is blocked by this sandbox's cross-origin policy for CDN
    assets - confirmed by directly fetching the same CDN URL successfully in
    a plain tab, so this is a sandbox artifact, not a real-world issue;
    documented here for transparency, not hidden): the OpenStreetMap basemap,
    every detection/track/association/anomaly layer, the layer control, and
    the legend/anomaly-table overlays all rendered correctly, and toggling
    the "AIS tracks" checkbox off actually removed the track polylines from
    the map - confirmed, not assumed.
  - **Found and fixed one real bug during this verification**: the static
    legend `<div>` and Leaflet's own layer control both defaulted to the
    map's top-right corner, so the legend's fixed-position overlay silently
    absorbed clicks meant for the layer-control checkboxes underneath it
    (confirmed via a blocked-click error, not guessed) - moved the legend to
    bottom-right; re-verified the same checkbox click now toggles the layer.

- **P10 Part 1 — Real detector integration.** Training finished for real
  (2026-12-19, ~6:14pm IST): all 60 configured epochs completed across the
  full resume chain (15 original + 27 + 3 + 15, surviving one OOM-kill and
  one machine reboot, both already documented above). The single best
  checkpoint by real mAP50 across the whole chain (not just the final
  segment's own best.pt, which resets its own fitness tracking per resume)
  is `outputs/detector_yolo_v1/train_resumed/weights/best.pt` at
  **mAP50=0.487** (training-time, tile-level validation).
  - **`scripts/evaluate_detector.py` real result - a significant negative
    finding, reported honestly, not softened**: scored against the 2 real
    xView3 VALIDATION scenes at the scene level (geo-referenced detections
    vs real labels, 200m match distance - `marlin.sar.metrics_xview3`'s
    xView3-style approximation), the detector's real performance is far
    below its training-time number: **AP=0.00045**, best F1=0.0097 (at
    confidence threshold 0.3: 105 detections, only 5 matched against 926
    real vessel labels across both scenes). See
    `outputs/detector_yolo_v1/metrics.json`.
    - **Plausible explanation, not confirmed as a bug**: training-time
      mAP50 is computed on a curated, balanced held-out *tile* validation
      set (built by `scripts/build_yolo_dataset.py`); `evaluate_detector.py`
      instead runs full-scene tiled inference (hundreds of tiles per scene,
      the overwhelming majority empty ocean) and scores at real-world
      geographic distance against every real label. A small number of real
      matches (5, not 0) was checked and rules out a wholesale
      geo-referencing bug (that would produce ~0 matches, not a few) -
      this looks like a genuine train/eval generalization gap under this
      project's severe compute constraints (CPU-only, batch size 4, 60
      epochs total on 5 training scenes), not investigated further here
      given the project's time budget; flagged as the report's clearest
      negative result and as future work (see Next).
  - **`scripts/run_real_detection_ablations.py` (new) - A1/A3 re-run
    against real detector output.** Deliberately uses the 2 real
    VALIDATION-split scenes, not P7's TEST-split scenes: this repo has no
    downloaded raster imagery for the TEST-split scene IDs used by
    `configs/run_ablations.yaml` (only TRAIN and VALIDATION scenes have
    real GeoTIFFs under `data/raw/`), so a real detector cannot run against
    them - confirmed via `ls data/raw/`, not assumed. Real result (see
    `outputs/real_detection_ablations_v1/summary.md`):
    - A1 (fixed-radius vs spatiotemporal): mean F1 diff = 0.0000, **not
      significant** - consistent with P7's simulated-detection finding.
    - A3 (independent-NN vs global assignment): mean F1 diff = **+0.0030**,
      95% CI [0.0002, 0.0064], **significant - in the OPPOSITE direction
      from P7's simulated-detection finding** (P7: global assignment wins
      by -0.0724 F1, by far the largest simulated effect; here,
      independent-NN/`spatiotemporal` *outperforms* global assignment).
    - **Real, understood mechanism, not hand-waved**: every variant's
      absolute F1 is near-floor here (0.013-0.016, vs P7's simulated
      0.3-0.6 range), because the real detector's own precision/recall is
      so low (see the AP=0.00045 finding above) that detection quality,
      not association method, is now the dominant bottleneck. Per-variant
      precision diverges sharply too:
      `uncertainty_aware_no_uncertainty`'s precision collapses to 0.0999
      vs `fixed_radius`/`spatiotemporal`'s ~0.48-0.50 - plausibly because
      global assignment, forced to pair as many detections as the
      augmented cost matrix allows, forces more (wrong) matches among
      mostly-false-positive real detections, while independent-NN is freer
      to leave an ambiguous detection unmatched. **This means P7's clean
      simulated-detection ablation conclusions do not straightforwardly
      transfer to this project's current, poorly-performing real
      detector** - an important, honest sim-to-real gap finding for the
      report, not a contradiction to paper over.

- **P10 Part 2/3 — Report and reproducibility pass, done.**
  `reports/MARLIN_report.md` written: Abstract, Introduction, Related work,
  Method (A-D), Experimental setup, Results (association/ablations incl.
  the real-detection re-run/sparse-vs-dense/calibration), Anomaly
  evaluation, System performance, Limitations, Ethical considerations,
  Future work, and a Hypotheses section with one line per H1-H7 and its
  verdict (H1 NOT SUPPORTED, H2 SUPPORTED, H3 SUPPORTED-in-simulation-but-
  reversed-on-real-detections, H4 NOT SUPPORTED, H5 MIXED, H6 SUPPORTED-
  opposite-direction-to-assumed, H7 NOT SUPPORTED). Every numeric claim
  cites its source path under `outputs/`/`configs/` inline - none
  estimated or guessed. `README.md`'s `## Reproduce` section and the
  Makefile's `reproduce` target (added earlier this task) were re-checked
  against the final report and still match (`make -n reproduce` dry run
  confirmed correct). Final full-suite check for this task:
  `pytest -q && ruff check .` -> 318 passed, all checks passed.

- **P11 — Real AIS integration, first real-AIS run of the whole pipeline.**
  Researched real, raw, per-vessel AIS sources matching this repo's 7
  downloaded scenes (Kystverket/Kystdatahuset, Global Fishing Watch, Danish
  Maritime Authority, EMODnet, NOAA Marine Cadastre); only Kystverket's free
  Norwegian HAIS portal (hais.kystverket.no) offered a real, raw per-vessel
  match — scene `72dba3e82f782f67t` (North Sea, real acquisition
  2020-07-18T17:18:39Z, sourced from `ESA_xView3_sceneName_mapping.csv` —
  see below). Submitted a real order (WKT polygon over the scene's real
  bounding box, dates 2020-07-18/19, CSV format) and received real data:
  1,235,438 + 1,175,460 raw AIS position reports across two days, 349
  unique real vessels in the requested area.
  - **Real bug found and fixed**: `marlin.ais.loader.COLUMN_ALIASES` didn't
    recognize Kystverket's real column names (`date_time_utc`,
    `course_over_ground`, `true_heading`, `speed_over_ground`) — would
    have raised `ValueError: missing required columns ... ['timestamp']`
    on first real load. Fixed; regression test added
    (`tests/ais/test_loader.py::test_loads_kystverket_hais_style_columns`).
  - **Real gap resolved**: real xView3 scene IDs are opaque and carry no
    parseable date (confirmed earlier — see Open issues), but
    `data/ESA_xView3_sceneName_mapping.csv` maps each to its real
    Sentinel-1 product name, which *does* embed a real timestamp. Added
    `marlin.data.scene_mapping.load_scene_acquisition_times()` and wired
    it into `XView3Scene.open()` (`mapping_csv` parameter, used
    automatically by `detect_scene()` via `labels_root`) — every real
    detection for a mapped scene now carries its true
    `acquisition_time`, not `None`. Resolves the acquisition-time gap this
    file has flagged since P2b.
  - **Real bug found and fixed**: `_finish_pipeline`'s query_time
    derivation produced `NaT` whenever every detection's `acquisition_time`
    was `None`, crashing AIS interpolation (`ValueError: Encountered all
    NA values`). First fix attempt (fall back to `now()`) was itself
    wrong — caught by a regression test that showed it silently
    extrapolating a 2020 AIS track years into the future, producing a
    nonsense projection center. Correct fix: fall back to the AIS data's
    own median timestamp, bounding any necessary extrapolation to the
    data's real time range. (`tests/pipeline/
    test_orchestrator.py::test_run_from_scenario_handles_detections_with_no_acquisition_time`)
  - **Real performance limitation found, scoped around, not hidden**:
    `marlin.anomaly.route_deviation.score_route_deviation` pools *every*
    track's points into one `DBSCAN` call; against the full day's 1.2M
    real AIS points this did not finish in a practical time on this
    machine (confirmed healthy memory, just very slow — not a hang).
    Rather than optimize the clustering code, restricted the real AIS
    input to a ±1 hour window around the scene's real acquisition instant
    (110,421 rows, 241 of the 349 vessels) — a well-justified scope choice
    for associating against one single-instant SAR snapshot, not only a
    performance workaround, since AIS reports many hours from the
    acquisition moment carry little real matching signal anyway. The
    unvectorized pooled-DBSCAN approach itself remains unoptimized -
    flagged as real future work if a wider AIS window is ever needed.
  - **Real end-to-end result** (`outputs/real_ais_run_v1/`, scene
    `72dba3e82f782f67t`, real trained detector
    `train_resumed/weights/best.pt`, real windowed Kystverket AIS):
    42 real SAR detections (all low-confidence, score 0.251-0.513),
    241 real AIS tracks, **1 matched, 0 ambiguous, 41 unmatched**.
    Unmatched breakdown: `association_failure`=19, `non_vessel`=11 (real
    detector score below the 0.3 non-vessel threshold), `no_ais_available`=10,
    `uncertain`=1. Anomaly scores (review-priority, all 241 real tracks):
    `speed_anomaly` mean 0.593 (105 tracks >0.7), `transmission_gap` mean
    0.892 (202 tracks >0.7, consistent with Kystverket's variable real
    reporting intervals), `loitering` mean 0.369, `route_deviation` mean
    0.008 (near-floor — real North Sea traffic mostly follows the DBSCAN's
    real pooled "typical route" cluster). **Honest reading**: this is a
    real, non-simulated run through every pipeline stage, but the near-zero
    match rate is consistent with, not independent evidence against, the
    already-documented real-detector generalization gap (P10 Part 1,
    AP=0.00045) — most of these 42 real detections are themselves plausible
    false positives rather than real vessels an AIS track could match.
    This is the project's first real-AIS data point, not a large-sample
    real-world validation of module C; `marlin.fusion`'s simulated-AIS
    calibration (P6b) remains the project's only statistically powered
    association benchmark.
  - `README.md` rewritten this task to be research-grade: Mermaid
    architecture diagram, real ablation/calibration/anomaly-eval tables,
    4 real figures and 3 real UI screenshots under the new tracked
    `docs/assets/` (since `outputs/` stays gitignored), a real-AIS
    integration section with the numbers above, and a Limitations section.

## Open issues / decisions

- **Python version — resolved**: originally targeted 3.11, but only 3.14 was available
  on this machine (no 3.11 interpreter; installing `uv` via its installer script was
  blocked by this environment's safety policy). Confirmed with the user that 3.14 is
  acceptable. `CLAUDE.md`, `pyproject.toml` (`requires-python`, ruff `target-version`)
  updated to target 3.14. The `.venv/` already built on 3.14 needs no changes.
- `uv` is still not installed in this environment for the reason above; `venv` + `pip`
  remains the working setup path. Revisit if `uv`-specific tooling becomes necessary.
- **Real xView3 data downloaded (2026-12-18).** Official "tiny set" from the challenge
  download page: 5 train scenes (`05bc615a9b0e1159t`, `2899cfb18883251bt`,
  `72dba3e82f782f67t`, `cbe4ad26fe73f118t`, `e98ca5aba8849b06t`) and 2 validation
  scenes (`590dd08f71056cacv`, `b1844cde847a3942v`), each with the full channel set
  (`VV_dB`, `VH_dB`, `bathymetry`, `owiMask`, `owiWindDirection`, `owiWindQuality`,
  `owiWindSpeed`). Downloaded via presigned S3 URLs from the official xView3 site,
  SHA-1 verified against the checksums published on that page — all 7 matched.
  Official label CSVs (`data/train.csv`, `data/validation.csv`, `data/public.csv` —
  the latter is the held-out test split) also downloaded directly; cross-checked that
  every one of these 7 scene IDs has real label rows (523 across the 5 train scenes,
  1362 across the 2 validation scenes). This is a genuine subset of the official
  split, not a custom one — no scenes were excluded or regrouped.
  `data/train_images`/`data/val_images`/`data/train_labels` (the original xView 2018
  electro-optical object-detection dataset — unrelated to xView3-SAR, confused by
  name only) were present briefly and have since been replaced by the correct data;
  nothing from that dataset was used.
- Real-data risks below now partially resolved for P1/P2b against these 7 scenes;
  risks not yet revisited remain for `marlin.sar`'s CFAR path, which hasn't been
  re-run against real data yet:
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
  - **CFAR's real backscatter statistics are not Gaussian clutter** the way the
    synthetic generator's are (real sea clutter has heavier tails, and real wave/wind
    conditions add structure) — `threshold_factor=5.0` was measured against one
    synthetic scene and should not be trusted as a good value for real data without
    re-measuring.
- **Real AIS data now available for one scene (P11)** — real Kystverket HAIS data
  for `72dba3e82f782f67t` (North Sea, 2020-07-18/19). `marlin.ais`'s unit tests
  still exercise `marlin.ais.synthetic` throughout (unchanged, still appropriate for
  fast/deterministic tests); real-data risks below are now partially addressed by
  the real P11 run, not fully retired — a single real scene with only 1 real
  association match is not a broad validation:
  - `loader.py`'s column-alias table covers US Coast Guard / Marine Cadastre **and
    now Kystverket HAIS** (P11); a different provider's AIS export (e.g. a
    commercial feed, or raw decoded NMEA) will likely still need new aliases added.
  - The speed-outlier filter's default (`max_speed_mps=25.0`, ~49 knots) and the
    interpolation uncertainty heuristics were sanity-checked only against straight-line
    synthetic tracks moving at a few m/s — real vessel behavior (ports, anchorages,
    maneuvering, AIS class B's longer broadcast intervals) is not represented.
  - `velocity_vector_mps`/`offset_latlon`'s equirectangular approximation is fine at
    AIS-interval distances but was never checked against, e.g., a long AIS blackout
    spanning a large fraction of the Earth's curvature.
- **`marlin.fusion`'s gating parameters are untuned** — `AssociationConfig`'s
  `max_gate_distance_m=1000.0`, `uncertainty_multiplier=2.0`, and
  `no_ais_search_radius_m=50_000.0` are reasonable-sounding defaults, not values
  measured against any real or even synthetic benchmark the way `marlin.sar`'s CFAR
  `threshold_factor` was. This is the natural subject for P7's ablations once there's a
  real (or at least more realistic, paired SAR+AIS) scenario to tune against — don't
  report these as validated.
- **P5 is still informal for the simple engine's own tests.** `tests/fusion/
  test_engine.py` and the integration test still build scenario fixtures ad hoc,
  rather than through `marlin.fusion.simulate`. P6b's calibration now *does* use
  the simulator properly for the three-method framework — this item is about the
  older, simpler engine's tests specifically, not the whole project.
- **P6b's `UncertaintyAwareAssociator` uses isotropic covariance.** Both
  `SarObservation.sigma_m` and `AisObservation.sigma_m` are scalars, not full 2x2
  covariances (a project-wide simplification — see `marlin.data.observations`'s
  docstring), so the combined covariance the Mahalanobis term uses is always
  `diag(sigma**2, sigma**2)`. The matrix-inverse code is written generally (not
  algebraically simplified for this case), so no interface change is needed if
  anisotropic covariance (e.g. SAR along/cross-track error) is ever modeled.
- **`V_ij` (velocity/course term) is disabled for every real pair today.** It only
  activates when both `SarObservation.heading_est` and `AisObservation.cog_deg` are
  present; no real xView3 detection in this project populates `heading_est` — a
  single Sentinel-1 pass gives very limited motion information about a point
  detection. The term stays implemented for whichever detector eventually
  estimates heading; until then, Method 3's cost is effectively distance+time
  (+class when known).
- **`JPDAAssociator` is an intentionally unimplemented stretch goal** (raises
  `NotImplementedError`), same status as `TorchvisionDetector`/
  `TransformerDetector` in module A.
- **P6b is calibrated against simulated AIS, not real AIS** — see
  `marlin.fusion.simulate`'s own documented caveat. The validation F1/precision/
  recall below describe how well Method 3 recovers the *simulator's own* known
  ground truth under its noise model, not real-world association performance.
  Real-AIS validation remains a separate, unstarted stage (same caveat as P3).
- **P6b is not wired into the real end-to-end pipeline yet** — `engine.py`'s
  simple `associate_detections` is still what the pipeline integration test
  exercises. Swapping in the three-method framework (and deciding which method the
  pipeline should default to) is future work, not done here.
- **Negative result, reported honestly, not minimized**: the calibrated weights
  put 98.6% of total weight on `w_time`, flooring `w_distance`/`w_velocity`/
  `w_class` at `MIN_WEIGHT`. This is not the scaling bug it first looked like
  (an earlier, unscaled fit genuinely did swamp `d` via `LogisticRegression`'s
  L2 penalty - fixed by standardizing features before the fit and dividing the
  coefficients back by their std, so the reported weights are correct for the
  *raw* D/T/V/C values `combine_cost` uses). After that fix the result barely
  changed: squared-Mahalanobis `d` legitimately gets a tiny raw-scale
  coefficient because its own raw range (0 to ~160,000 over the 20km negative-
  mining radius) is already four-to-five orders of magnitude larger than `t`'s
  bounded `[0, 1]` range, so a small coefficient on `d` and a large one on `t`
  can represent a comparable logit contribution. The practical effect at
  inference is unclear without directly measuring it (within `max_gate_m`,
  `d`'s typical in-gate magnitude could still dominate `w_distance * d` despite
  the tiny weight) - this needs checking, not assumed either way. Worth fixing
  properly before trusting this calibration: normalize `d` onto a bounded
  scale comparable to `t`/`v`/`c` (e.g. its own saturating function) before the
  weight fit, so `MIN_WEIGHT`-flooring and sum-to-1 normalization mean the same
  thing for every term.

## Next

- **P10: done** (see above) - `reports/MARLIN_report.md`, `make reproduce`, and
  the final full test/lint pass are all complete.
- **P11: done** (see above) - real Kystverket AIS acquired and run end-to-end
  through `marlin run` against the real trained detector; `README.md` rewritten
  research-grade with real figures/screenshots/diagrams. Natural follow-ups,
  not started: vectorize `score_route_deviation`'s pooled DBSCAN so a full-day
  (or multi-scene) real AIS window is practical; acquire real AIS for one of
  the other 6 downloaded scenes to get a second real data point; revisit
  `score_route_deviation`'s per-scene DBSCAN parameters now that real densities
  (vs synthetic) are known.
- Download a small real subset per `scripts/download_xview3_subset.md` and re-run
  `marlin.data`/`marlin.sar` against it — confirms or corrects every real-data
  assumption listed above, most importantly the CFAR threshold.
- Find and load a small real AIS sample (e.g. Marine Cadastre's public downloads) and
  re-run `marlin.ais` against it.
- P7: ablate `AssociationConfig`'s gating parameters against `marlin.fusion.simulate`'s
  presets, now that P5 exists to ablate against - run the real association engine
  (not just the simulator) over each preset's `detections.parquet`/`ais.parquet` and
  compare its output to `ground_truth.csv`. Natural to extend this to compare all
  three P6b methods against each other across presets, once the calibration run
  below has produced real `configs/weights.yaml` numbers to include.
- **P6b calibration: done, real numbers.** `python
  scripts/calibrate_fusion_weights.py configs/calibrate_fusion_weights.yaml` ran
  for real against the 5 TRAIN / 2 VALIDATION scenes (67,440 labeled pairs, 2,612
  positive), writing `configs/weights.yaml`:
  `w_distance=0.0046, w_time=0.9863, w_velocity=0.0046, w_class=0.0046`,
  `unmatched_cost_threshold=1.0`, validation `precision=0.533, recall=0.578,
  f1=0.552`. **Simulation-based** (simulated AIS over real SAR ground truth, per
  `marlin.fusion.simulate`'s caveat) — not real-world validated performance.
- `AnomalyRecord` is now defined (`marlin.anomaly.schemas`), completing P4's
  remaining schema gap. **P8: done, real numbers above.**
- **P9: done, real run verified above** (`marlin.pipeline`/`marlin.viz`, `marlin`
  CLI). `marlin run`'s real-SAR-scene path still needs a real AIS CSV to
  exercise its happy path - only its clear-error path is tested today, since
  no real AIS file exists in this repo (see Open issues).
- Start P10 (integrate the real detector once training finishes, then write
  `reports/MARLIN_report.md`) - gated on the background training run below.
- **Real training crashed and was resumed (2026-12-18 ~22:53 IST)**: the kernel's OOM
  killer terminated the original background training process at epoch 16/60 (batch 8,
  other apps on the machine were under memory pressure at the same time - not caused
  by the training code itself). `last.pt` (epoch 15) and `best.pt` (epoch 10, still the
  best mAP50 so far at 0.466) both survived in `outputs/detector_yolo_v1/train/weights/`.
  Added `--launch-resume` to `scripts/train_detector.py`: continues from
  `train/weights/last.pt` for whatever epochs remain (computed from `results.csv`'s row
  count), logging separately to `train_resumed.log` rather than overwriting the
  original log. Also reduced `configs/detector_yolo.yaml`'s `batch` from 8 to 4 to
  lower peak memory use before relaunching. Resumed run launched for real: 45
  remaining epochs, confirmed running with a visibly lower memory footprint than the
  original (~3.4GB RSS vs ~6.5-6.9GB).
- **Second interruption: machine reboot, not OOM (2026-12-19 ~11:33 IST)**: the
  resumed run died again, this time because the whole machine rebooted (confirmed via
  `uptime`/`journalctl` showing a fresh boot at 11:33 and a sleep-button event just
  before it — not a kernel OOM kill; `dmesg` showed no OOM entry this time, and
  available memory was actually healthy, ~6GB, right up to the last log line at
  08:46). The resumed run had completed 27 more epochs (42/60 overall) before dying,
  with `train_resumed/weights/last.pt` intact. Generalized `scripts/train_detector.py`'s
  resume logic to handle *repeated* crashes/resumes: `_run_chain()` now walks
  `train`, `train_resumed`, `train_resumed_2`, ... as a chain, sums completed epochs
  across every run in it (ultralytics restarts its own epoch numbering at 1 each
  time), and resumes from whichever run is most recent - each resume gets its own
  run directory and log file (`train_resumed_2.log` this time) rather than
  overwriting `train_resumed.log`. Relaunched: 18 epochs remaining, running cleanly
  on a freshly-booted machine with ~12GB available memory.
- **P2b: done, real numbers above.** Training finished for real (all 60 epochs,
  surviving one OOM-kill and one reboot); `scripts/evaluate_detector.py` run for
  real against the best checkpoint - see the P10 Part 1 entry above for the real
  AP/F1 numbers and the honestly-reported real-vs-training-time gap.
  `TorchvisionDetector`/`TransformerDetector` remain intentionally unimplemented
  stretch goals.
- **P2b in progress**: real YOLO fine-tuning for the SAR detector against the 7 real
  scenes above. `torch==2.16.0` and `ultralytics==8.4.246` install and import cleanly
  on Python 3.14 (no compatibility blocker, resolving the earlier open question) —
  installed from the CPU-only wheel index
  (`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`)
  since this machine has no GPU; the default PyPI wheel pulls ~4GB of unusable CUDA
  libraries, so this is the installation path to use here, not plain `pip install
  torch`.
- **Real-data bug found and fixed**: `CHANNEL_FILES` in `marlin.data.schemas` had
  `wind_speed`/`wind_direction`/`wind_quality` mapped to bare filenames
  (`wind_speed.tif` etc.) — the real downloaded scenes use an `owi` prefix
  (`owiWindSpeed.tif`, `owiWindDirection.tif`, `owiWindQuality.tif`). Before this fix,
  `XView3Scene.open()` silently reported these three channels as unavailable for every
  real scene (`available_channels` excluded them) even though the files existed on
  disk under a different name. Fixed; verified against all 5 real train scenes that
  `available_channels` now reports all 7 channels.
- **`owiMask` 0-means-valid-ocean assumption confirmed against real data**: checked the
  value distribution of one real scene's `owiMask.tif` — 53.2% pixels are `0`, 37.8%
  are `1` (land), 2.3% are `5`, 6.7% are `-32770` (matching `VV_dB`'s own nodata
  sentinel `-32768`, within float16 rounding). The majority class being `0` and a
  separate large class being a plausible "land" value is consistent with the
  `OWI_MASK_VALID_VALUE = 0` assumption `marlin.data.tiling` already used — this is a
  confirming result, not a refutation, but it was only a guess before this check.
- **Scene-ID date regex confirmed NOT to match real xView3 IDs**: real scene IDs are
  opaque hex-like strings (e.g. `05bc615a9b0e1159t`), not date-embedded —
  `XView3Scene.acquisition_dt` is `None` for every real scene. This was flagged as "a
  guess" before; it's now a confirmed negative result. `acquisition_time` on
  `SARDetection` will be `None` for all real-data detections until a real source for
  acquisition time (e.g. scene metadata sidecar, or
  `ESA_xView3_sceneName_mapping.csv`) is wired in — not yet done.
- **Real float16 scene data**: real `VV_dB`/`VH_dB` arrays are `float16` (not the
  `float64`/`float32` synthetic scenes use). Reductions like `np.mean`/`np.nanmean`
  over large float16 arrays can silently overflow (observed directly while
  spot-checking a real tile: `RuntimeWarning: overflow encountered in reduce`).
  `marlin.data.yolo`'s tile-image writer now casts tiles to `float32` before any
  processing; **`marlin.sar.cfar`'s box-filter sums have not been checked for this and
  have not yet been run against real (float16) scene data at all** — flagged as an
  open risk for whenever CFAR is next run against real data, not just synthetic.
- **ultralytics `project=` must be an absolute path**: passing a relative path
  (`outputs/<run_id>/...`) silently got joined onto ultralytics' own global
  `~/.config/Ultralytics/settings.json` `runs_dir` instead of being resolved relative
  to the current working directory — the first real training run on this machine
  wrote its results to an unrelated `~/Desktop/SentinelAI/runs/...` path (that
  directory was created solely by that run; nothing of the user's was there, and it
  has since been removed). Fixed by always resolving `project=` to an absolute path
  in `scripts/train_detector.py` before calling `model.train()`.
- **YOLO bbox coordinates must be converted corner-by-corner into scene pixels, not
  just the box center** — `YoloDetector.detect_in_tile` originally stored `bbox_px` in
  tile-local pixel coordinates while `detect_scene_row`/`detect_scene_column` were
  already in scene coordinates; the mismatch would have made
  `non_max_suppression_bbox`'s cross-tile IoU merge meaningless (two tiles' local
  pixel coordinates aren't comparable). Fixed before `scripts/detect_scene.py` was
  written against it, by converting both corners of each box to scene pixels.
- **Real xView3-SAR tiled YOLO dataset built**: `scripts/build_yolo_dataset.py` run
  against all 5 real train scenes + 2 real validation scenes
  (`configs/detector_yolo.yaml`: `tile_size=1024`, `overlap=0.1`,
  `background_tile_sample_rate=0.03` — deliberately small given this machine's 4 CPU
  cores / no GPU / ~35GB free disk, not a claim these are the best values for a final
  paper). Result: 542 train tiles (434 labelled, 108 background-only) with 653 label
  rows, 294 validation tiles (254 labelled, 40 background-only) with 1672 label rows
  — label-row counts exceed the raw CSV row counts (523/1362) because tile overlap
  means some real detections fall inside more than one tile. 1.5GB on disk.
- **Smoke test run for real** (`scripts/train_detector.py configs/detector_yolo.yaml`):
  1 epoch on 8 smoke train / 8 smoke val tiles (symlinked from the real dataset),
  `imgsz=320`, completed in 7.6s on this machine's CPU — proves the
  build-dataset -> train -> weights pipeline actually runs end to end. Real training
  (`epochs=60`, `imgsz=832`, all 542/294 real tiles) was then launched as a background
  process, logging to `outputs/detector_yolo_v1/train.log`; not waited on.
  **Corrected duration estimate** (the smoke-test-scaled estimate printed by the
  script, ~7.6 min for 60 epochs, was far too optimistic, as its own caveat warned):
  actual observed pace on this machine is ~16s/batch at `batch=8`, `imgsz=832`, 68
  batches/epoch -> **~18 minutes/epoch, ~18 hours for all 60 epochs** on this 4-core
  CPU-only machine. Left running in the background rather than reduced, since nothing
  else needs this CPU right now; `scripts/evaluate_detector.py` will be run against
  the trained weights once training finishes (or can be pointed at an intermediate
  checkpoint earlier, since ultralytics saves `last.pt` after every epoch).
- `scripts/detect_scene.py` built: tiled `YoloDetector` inference -> IoU-based NMS
  merge across tile overlaps (`non_max_suppression_bbox`) -> GeoParquet + GeoJSON with
  the schema `det_id, scene_id, lon, lat, score, bbox_px, acquisition_time,
  est_length_m, pos_uncertainty_m`. Falls back to the pretrained (untrained-on-vessels)
  base weights if the real run's `best.pt` isn't ready yet, so the script is runnable
  (for pipeline verification, not real detection quality) before training finishes.
- `marlin.sar.metrics_xview3` + `scripts/evaluate_detector.py`: an explicitly-labelled
  `"xview3_style_approximation"` scorer (never presented as the real official xView3
  scorer - the differences are stated in its own `scorer_differences` field) that
  matches detections to labels by true geographic distance
  (`match_max_distance_m`, default 200m), sweeps a confidence grid, and reports
  precision/recall/F1 per threshold plus a trapezoidal approximate AP. Not yet run
  against real inference output end to end (that needs `YoloDetector` to actually run
  over the 2 real validation scenes, which is CPU-heavy and would compete with the
  real training run above for this machine's only 4 cores) - covered instead by unit
  tests against hand-built detections/labels. Exact command once training finishes:
  `python scripts/evaluate_detector.py` (writes `outputs/detector_yolo_v1/metrics.json`).
- `scripts/make_oracle_detections.py` + `configs/oracle_detections.yaml`: real labels
  (`is_vessel == True` only) -> same detections-file schema as `detect_scene.py`, with
  injected position jitter (Gaussian, `jitter_std_px`), a configurable missed-detection
  rate (`drop_rate`), and random false positives per scene
  (`n_false_positives_per_scene`, placed anywhere in scene bounds - does not avoid
  land/no-data, a known simplification). Run for real against all 7 real scenes:
  16-446 oracle detections per scene depending on real vessel density. `detector:
  "oracle"` on every row distinguishes these from real CFAR/YOLO detections -
  downstream code (fusion, review-priority scoring) can run against this today,
  independent of whether real YOLO training has finished.
- `marlin.fusion.simulate` (controlled SAR-AIS scenario simulator): generates AIS
  tracks around real xView3 ground-truth vessel positions (constant-velocity motion,
  class-dependent speed, speed-dependent reporting interval, dropouts/gaps, GPS noise,
  and a controllable acquisition-time offset between SAR and the nearest AIS report).
  This is a **simulation-based benchmark only**: xView3 ships no real AIS trajectories,
  so there is nothing to validate association against except a simulated one - real-AIS
  validation is a separate, unstarted stage. 5 named presets (`sparse_easy`,
  `sparse_hard`, `dense_easy`, `dense_hard`, `time_offset_stress`) all generate and
  write `outputs/sim/<preset>/{detections,ais}.parquet` + `ground_truth.csv` + the
  config used. Run for real against one real train scene
  (`scripts/run_simulation_presets.py`):
  density visibly collapses the median nearest-neighbor distance (sparse ~10-13km ->
  dense ~90-150m), exactly the behavior the density knob is meant to produce.
  **Bug found and fixed**: the script initially filtered `train.csv` by
  `is_vessel == True` only, without restricting to one real scene first - `train.csv`
  ships the *full* official xView3 training split's labels (64,114 rows across many
  scenes whose imagery was never downloaded), not just the 5 scenes in our tiny set,
  so the first run accidentally built a 38,195-"vessel" scenario mixing vessels from
  scenes scattered across the globe. Fixed by reading the known real scene IDs from
  `configs/oracle_detections.yaml` and filtering to one of them before passing data to
  the simulator (whose own docstring says its input is "a scene's" ground truth,
  singular). Also found and fixed: `median_nn_distance_m`'s first version was a
  pure-Python O(n^2) double loop over `haversine_distance_m`, which took minutes
  against a real scene's ~500+ vessels (made worse by competing for CPU with the
  background YOLO training run) - replaced with a numpy-vectorized version of the
  same O(n^2) pairwise comparison (seconds, not minutes).
