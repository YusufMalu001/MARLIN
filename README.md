# MARLIN

**M**aritime **A**ssociation, **R**econnaissance and **L**ogic for **I**ntelligence from **N**etworked sensors.

A research-grade, reproducible SAR-AIS fusion framework for maritime vessel detection, association, and anomaly intelligence, built on the xView3 dataset. Every number, figure and screenshot below is produced by a real run of this codebase against real xView3 imagery — none is a mockup or placeholder. Full writeup: [reports/MARLIN_report.md](reports/MARLIN_report.md). Formal research-paper rewrite of the same results (LaTeX, two-column CVPR-format, compiled PDF included): [reports/paper/main.pdf](reports/paper/main.pdf). Running log of what's done, what's next, and every decision's reasoning: [PROGRESS.md](PROGRESS.md).

## What this is

MARLIN fuses Synthetic Aperture Radar (SAR) vessel detections with Automatic Identification System (AIS) tracks to:

- **Detect** vessels in SAR imagery — a classical CFAR baseline and a fine-tuned YOLO detector (module A)
- **Process** AIS broadcasts: clean, interpolate, and track per vessel, with explicit uncertainty on every interpolated point (module B)
- **Associate** SAR detections with AIS tracks in space and time — the project's primary contribution, three methods from a naive baseline up to a calibrated, uncertainty-aware global assignment (module C)
- **Score** AIS-unmatched observations and behavioral anomalies for human review priority — never a verdict (module D)

### Architecture

```mermaid
flowchart LR
    subgraph A["Module A — SAR detection"]
        A1[xView3 SAR scene] --> A2[Tiled CFAR / YOLO detector]
        A2 --> A3[Geo-referenced SAR detections]
    end
    subgraph B["Module B — AIS processing"]
        B1[Raw AIS broadcasts] --> B2[Clean + filter outliers]
        B2 --> B3[Per-mmsi tracks]
        B3 --> B4["Interpolate position<br/>(method + uncertainty)"]
    end
    subgraph C["Module C — Association engine<br/>(primary contribution)"]
        C1["Method 1: fixed-radius"]
        C2["Method 2: spatiotemporal"]
        C3["Method 3: uncertainty-aware<br/>(calibrated, global assignment)"]
    end
    subgraph D["Module D — Anomaly intelligence"]
        D1[AIS-unmatched scoring]
        D2[Loitering]
        D3[Route deviation]
        D4[Speed anomaly]
        D5[Transmission gap]
    end
    A3 --> C3
    B4 --> C3
    C1 -.-> C3
    C2 -.-> C3
    C3 --> D1
    B3 --> D2 & D3 & D4 & D5
    D1 & D2 & D3 & D4 & D5 --> E["Interactive map<br/>(marlin.viz)"]
```

## Key real results

Every figure here traces to a real file under `outputs/` ([reports/MARLIN_report.md](reports/MARLIN_report.md) cites each one inline). All association/anomaly numbers marked **SIMULATION-BASED** use simulated AIS over real xView3 SAR ground truth (no real AIS feed existed in this repo until the Kystverket integration below) — they measure the pipeline's internal logic, not real-world deployed accuracy.

### Association ablations (`outputs/ablations_v1/`)

| Ablation | mean F1 diff | 95% CI | significant | finding |
|---|---|---|---|---|
| A1: fixed-radius vs spatiotemporal | +0.0102 | [−0.0033, 0.0224] | No | motion compensation alone: no clear effect |
| A2: spatial-only vs spatiotemporal | −0.0058 | [−0.0101, −0.0020] | Yes | time-gating helps, modestly |
| A3: independent-NN vs global assignment | **−0.0724** | [−0.0924, −0.0534] | Yes | **by far the largest effect** — global assignment is the real driver |
| A4: without vs with Mahalanobis uncertainty | −0.0086 | [−0.0185, 0.0014] | No | no significant effect once A3's assignment is fixed |

<img src="docs/assets/ablation_bars.png" width="650" alt="Bar chart of the four ablations' mean F1 difference with 95% CI error bars">

**Sparse → dense** and **AIS timing-noise** sweeps both show the expected monotonic decline:

<p>
<img src="docs/assets/f1_vs_density.png" width="420" alt="Association F1 vs vessel density multiplier, declining from ~0.97 to ~0.91">
<img src="docs/assets/f1_vs_time_offset.png" width="420" alt="Association F1 vs AIS timing-offset noise, declining from ~0.97 to ~0.37">
</p>

**Confidence calibration** is badly miscalibrated on the TEST-split scenes (ECE ≈ 0.58 — true matches' mean predicted confidence sits far below their empirical accuracy), a real, honestly-reported negative finding:

<img src="docs/assets/reliability_diagram.png" width="420" alt="Reliability diagram showing predicted confidence around 0.05 against empirical accuracy around 0.63">

### Calibration (`configs/weights.yaml`)

Method 3's cost weights, fit by logistic regression over 67,440 labeled simulated pairs (2,612 positive) on 5 real TRAIN scenes, validated on 2 real VALIDATION scenes:

| w_distance | w_time | w_velocity | w_class | precision | recall | F1 |
|---|---|---|---|---|---|---|
| 0.0046 | 0.9863 | 0.0046 | 0.0046 | 0.533 | 0.578 | 0.552 |

### Anomaly evaluation (`outputs/anomaly_eval_v1/`)

Synthetic anomalies injected into 181 simulated AIS tracks over 2 real TRAIN scenes, scored against a random baseline PR-AUC of ~0.07:

| category | PR-AUC | precision@K | event-level recall | n_injected |
|---|---|---|---|---|
| loitering | 0.338 | 0.500 | 0.231 | 13 |
| route_deviation | 0.193 | 0.238 | 0.545 | 11 |
| speed_anomaly | **0.535** | 0.565 | 1.000 | 13 |
| transmission_gap | 0.162 | 0.125 | 1.000 | 13 |

### Real detector evaluation — the project's clearest negative result (`outputs/detector_yolo_v1/metrics.json`)

Trained 60 epochs on 5 real xView3 scenes (CPU-only, surviving one OOM-kill and one machine reboot — see [PROGRESS.md](PROGRESS.md)):

| | training-time (tile validation) | real-scene evaluation |
|---|---|---|
| metric | mAP50 = **0.487** | AP = **0.00045**, best F1 = 0.0097 |

Training-time validation does **not** predict real-scene performance — reported honestly as this project's biggest open problem, not softened. See [reports/MARLIN_report.md §5.3](reports/MARLIN_report.md) for the full analysis.

### Real-detection ablation re-run (`outputs/real_detection_ablations_v1/`)

Re-running A1/A3 against the trained detector's real output (not simulated detections) reverses A3's conclusion:

| Ablation | simulated detections | real detections |
|---|---|---|
| A1: fixed-radius vs spatiotemporal | +0.0102 (not sig.) | 0.0000 (not sig.) |
| A3: independent-NN vs global assignment | **−0.0724** (global wins) | **+0.0030** (independent-NN wins) |

Every variant's F1 is near-floor on real detections (0.013–0.016) — detection quality, not association method, is now the bottleneck. A real, important sim-to-real gap, not a contradiction swept under the rug.

### Real AIS integration (Kystverket HAIS)

No real AIS feed shipped with the original xView3 tiny-set. This project's own 7 downloaded real scenes were matched against their real acquisition dates via `data/ESA_xView3_sceneName_mapping.csv`, then real historical AIS for one scene (`72dba3e82f782f67t`, North Sea, 2020-07-18) was obtained for free from [Kystverket's Historic AIS portal](https://hais.kystverket.no/) — 1.2M+ real AIS messages, 349 real vessels, covering the scene's exact bounding box and acquisition date. `marlin run`'s real-AIS happy path (previously only error-tested, since no real AIS file existed) now runs end-to-end against this real data.

**Real end-to-end result** (`outputs/real_ais_run_v1/`, real trained detector, real AIS windowed to ±1h around the scene's real acquisition instant — 110K messages, 241 of the 349 real vessels; the full day's AIS pooled into one DBSCAN clustering call inside anomaly scoring was impractically slow on this machine, so the window is a well-justified scope choice, not only a performance shortcut, for associating against one single-instant SAR snapshot):

| | value |
|---|---|
| real SAR detections | 42 (all low-confidence, score 0.25–0.51) |
| real AIS tracks | 241 |
| matched / ambiguous / unmatched | 1 / 0 / 41 |
| unmatched reasons | `association_failure`=19, `non_vessel`=11, `no_ais_available`=10, `uncertain`=1 |
| anomaly means (review-priority) | `transmission_gap` 0.89, `speed_anomaly` 0.59, `loitering` 0.37, `route_deviation` 0.01 |

<img src="docs/assets/real_ais_run_map.jpg" width="700" alt="Real-AIS pipeline run map over the North Sea, showing real vessel tracks and SAR detections near Stavanger, Norway">

**Honest reading**: a near-zero match rate on real data is consistent with, not independent evidence against, the detector's already-documented real-scene generalization gap above (AP=0.00045) — most of these 42 real detections are themselves plausible false positives, not missed real vessels. This is the project's first real, non-simulated AIS data point, not a large-sample validation of the association engine; the simulated-AIS calibration above remains the project's only statistically powered association benchmark.

## Screenshots — the interactive map (`marlin.viz`)

Real output of `marlin demo --preset dense_hard`, opened in a browser:

<img src="docs/assets/map_ui_screenshot.jpg" width="700" alt="Interactive Leaflet map showing SAR detections, AIS tracks, associations, a legend and an anomaly table">

Toggling the `speed_anomaly` layer on (red markers):

<img src="docs/assets/map_ui_speed_anomaly.jpg" width="700" alt="The same map with the speed_anomaly layer toggled on, showing red anomaly markers over the AIS tracks">

Every anomaly popup and the table header literally read *"review priority, not a finding of wrongdoing"* — the project's terminology policy enforced in the UI, not just in prose.

## Hypotheses (full verdicts in [reports/MARLIN_report.md §11](reports/MARLIN_report.md))

| # | Hypothesis | Verdict |
|---|---|---|
| H1 | Motion compensation beats no motion model | NOT SUPPORTED |
| H2 | Time-gating beats spatial-only gating | SUPPORTED |
| H3 | Global assignment beats independent nearest-neighbour | SUPPORTED in simulation — **reversed** on real detections |
| H4 | Mahalanobis uncertainty beats plain Euclidean distance | NOT SUPPORTED |
| H5 | Anomaly detectors recover injected synthetic anomalies | MIXED |
| H6 | SAR+AIS evidence changes AIS-unmatched review flags vs. AIS-only | SUPPORTED, opposite direction to assumed |
| H7 | The trained detector achieves usable real-scene detection performance | NOT SUPPORTED |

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
docs/assets/  tracked figures/screenshots referenced by this README (committed, unlike outputs/)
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
9. **End-to-end pipeline, real scene + real AIS** (needs step 2's weights and a real AIS CSV — e.g. from [Kystverket's HAIS portal](https://hais.kystverket.no/) for a scene/date/area matching one of your downloaded scenes, found via `data/ESA_xView3_sceneName_mapping.csv`; for a single-instant SAR scene, window the AIS data to a few hours around the scene's real acquisition time first — the full-day file is real but makes anomaly scoring's pooled DBSCAN step impractically slow):
   ```bash
   .venv/bin/marlin run --scene <scene_id> --split <train|validation> \
     --ais <path to a real AIS CSV, windowed around the scene's acquisition time> \
     --config configs/detector_yolo.yaml \
     --weights <path to best.pt> --out outputs/real_ais_run_v1
   ```

## Important terminology

This project never calls an unmatched SAR detection a "dark vessel." The correct term is **AIS-unmatched observation**, always carrying an `unmatched_reason` hypothesis. An anomaly score means "deserves review," not "illegal activity." See [CLAUDE.md](CLAUDE.md) for the full rationale.

## Limitations

The headline ones — full list in [reports/MARLIN_report.md §8](reports/MARLIN_report.md):

- Every association/anomaly/calibration number above is **SIMULATION-BASED** except the one real-AIS integration run described above, which covers a single scene.
- The trained detector does not generalize from training-time tile validation to real-scene scoring (H7, NOT SUPPORTED) — this project's clearest open problem.
- Confidence calibration does not transfer across scene sets (ECE ≈ 0.58 on TEST-split scenes).
- CPU-only training and inference: hours to train, 15–20 minutes per scene to run real detection — impractical for time-sensitive deployment as built today.
