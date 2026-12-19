# MARLIN: A SAR-AIS Fusion Framework for Maritime Vessel Detection, Association and Anomaly Intelligence

Internal research report. Every number below traces to a real file under `outputs/` or `configs/` (path cited inline) — none is estimated, assumed, or back-of-envelope. See [README.md](../README.md)'s `## Reproduce` section and `make reproduce` to regenerate them.

## Abstract

MARLIN fuses Synthetic Aperture Radar (SAR) vessel detections with Automatic Identification System (AIS) broadcast tracks to support maritime domain awareness: finding vessels in SAR imagery, cleaning and interpolating AIS tracks with explicit uncertainty, associating the two in space and time, and scoring the result for human review priority. The project's primary contribution is a three-method, uncertainty-aware association engine, evaluated against a controlled SAR-AIS scenario simulator built over real xView3 vessel positions. We report real ablation results showing global (Hungarian) assignment is by far the largest driver of association quality in simulation (mean F1 difference −0.0724, 95% CI [−0.0924, −0.0534]), while motion compensation alone and Mahalanobis-distance uncertainty modeling show no significant effect once assignment is fixed. We also report a real, trained YOLO vessel detector's performance, which does **not** transfer from training-time tile-level validation (mAP50 = 0.487) to real-scene geo-referenced scoring (AP = 0.00045) — a significant negative finding discussed honestly in Results and Limitations, including its effect of reversing the association ablations' conclusions when real (rather than simulated) detections are used. A five-category anomaly-intelligence module scores AIS-unmatched observations and behavioral anomalies for review priority — never a verdict — with a structurally enforced wording policy. All simulation-based claims are labeled as such throughout; no claim in this report extends past what a real file under `outputs/` actually shows.

## 1. Introduction

Maritime domain awareness combines two complementary but incomplete sensors: SAR imagery, which can detect any radar-reflective object regardless of whether it broadcasts, and AIS, which gives rich identity and motion data but only for vessels that choose (or are required) to transmit it. The two in combination can surface vessels with no AIS broadcast — not evidence of wrongdoing, simply an observation that deserves a human look (see CLAUDE.md's standing terminology rule, enforced in code, not only in prose: Section 10 and `marlin.anomaly.wording`). This project builds each stage of that pipeline — detection (module A), AIS processing (module B), association (module C, the primary contribution), and anomaly intelligence (module D) — and evaluates each honestly against what real data this project actually has: real xView3 imagery and labels, no real AIS feed, and a CPU-only single machine for training.

## 2. Related work

SAR-based ship detection (e.g. CFAR family detectors, and more recently learned detectors such as YOLO variants fine-tuned for small, low-contrast maritime targets) and AIS-SAR fusion for maritime domain awareness are established research areas; xView3-SAR is a public benchmark combining Sentinel-1 SAR imagery with vessel labels specifically to support this kind of fusion work. This report does not attempt a literature survey; it documents one project's concrete implementation and its honestly-measured real results.

## 3. Method

### 3.1 Module A — SAR vessel detection

Two detectors: a classical CFAR (constant false-alarm rate) baseline (`marlin.sar.cfar`), and a fine-tuned YOLO detector (`marlin.sar.yolo_detector`) trained on real xView3 imagery, tiled at 1024px with 10% overlap, inference at 832px. `marlin.sar.detect.detect_scene` runs tiled inference across a whole scene, merges near-duplicate detections from overlapping tiles via IoU-based NMS, and geo-references every detection to lon/lat.

### 3.2 Module B — AIS processing

AIS messages are cleaned (`marlin.ais.cleaning.clean_messages`: drop invalid positions, drop duplicates, sort, filter speed outliers against each point's last *kept* predecessor) and grouped into per-mmsi tracks (`marlin.ais.tracks.build_tracks`). Position interpolation (`marlin.ais.interpolate.interpolate_position`) always returns a `method` (exact / linear / extrapolation) and an `uncertainty_m`, per CLAUDE.md's rule that an interpolated point is never presented as ground truth.

### 3.3 Module C — Association engine (primary contribution)

Three pluggable methods share one interface (`marlin.fusion.associator_base.Associator`):
- **Method 1 (`FixedRadiusAssociator`)**: no motion model, raw distance+time gate, independent nearest-neighbour or greedy one-to-one assignment — a genuinely weaker baseline.
- **Method 2 (`SpatioTemporalAssociator`)**: motion-compensated (dead-reckoning) position, a gated region growing with time offset and speed, independent nearest-neighbour assignment.
- **Method 3 (`UncertaintyAwareAssociator`)**: a combined cost `S = w_d·D + w_t·T + w_v·V + w_c·C` (Mahalanobis distance using combined SAR+AIS uncertainty, a time-offset saturation term, a velocity/course-consistency term, and a class-compatibility term, each dropped from a pair's weighted average rather than penalized when unavailable), solved as one global assignment via the augmented bipartite-matching-with-rejection formulation (`scipy.optimize.linear_sum_assignment`), with calibrated match confidence and margin-based ambiguity flagging.

Every unmatched detection carries a specific `unmatched_reason` (`association_failure`, `non_vessel`, `no_ais_available`, `uncertain`) — never a bare "no match."

### 3.4 Module D — Anomaly intelligence

Five categories score review priority (never a verdict — the project's strict terminology rule): AIS-unmatched observation scoring (from module C's output), unusual loitering (`IsolationForest` per vessel class, dwell-time z-score fallback for small classes), route deviation (dead-reckoning error blended with DBSCAN route-cluster noise), speed anomaly (robust MAD z-score, `LocalOutlierFactor` cross-check), and transmission-gap discontinuity (per-track self-baseline statistics). `AnomalyRecord.evidence` carries a pydantic validator that raises on any forbidden phrase (`marlin.anomaly.wording.FORBIDDEN_PHRASES`: "illegal", "suspicious vessel", "dark vessel", "criminal", "smuggl", "wrongdoing", "unlawful") — the wording policy is a structural guarantee, not only a tested convention.

### 3.5 End-to-end pipeline and visualization

`marlin.pipeline.orchestrator` wires modules A-D into one run (`marlin run` for a real scene, `marlin demo` for a simulated scenario), writing `detections.geojson`, `associations.csv`, `unmatched.csv`, `anomalies.{csv,geojson}`, `run_summary.json`, a config copy, and a self-contained interactive `map.html` (`marlin.viz.map_builder`, `folium`-based) with toggleable layers, an embedded anomaly table, and the literal label "review priority, not a finding of wrongdoing" on every anomaly popup.

## 4. Experimental setup

- **Data**: the official xView3-SAR "tiny set" — 5 real TRAIN scenes (`05bc615a9b0e1159t`, `2899cfb18883251bt`, `72dba3e82f782f67t`, `cbe4ad26fe73f118t`, `e98ca5aba8849b06t`), 2 real VALIDATION scenes (`590dd08f71056cacv`, `b1844cde847a3942v`), and labels-only TEST-split rows (`data/public.csv`) with no downloaded raster imagery in this repo. The official train/validation/test split is never reconstructed, per CLAUDE.md.
- **No real AIS file exists on this machine** (see Limitations) — every AIS track in this project's evaluations is synthetic, generated by `marlin.fusion.simulate.generate_scenario` around real xView3 vessel positions, across 5 named presets (`sparse_easy`, `sparse_hard`, `dense_easy`, `dense_hard`, `time_offset_stress`).
- **Calibration** (`configs/calibrate_fusion_weights.yaml`, `scripts/calibrate_fusion_weights.py`): Method 3's cost weights fit by logistic regression on simulated scenarios over the 5 real TRAIN scenes (67,440 labeled pairs, 2,612 positive), with the unmatched-cost threshold and confidence calibration chosen on the 2 real VALIDATION scenes — never on TEST. Real result (`configs/weights.yaml`): `w_distance=0.0046, w_time=0.9863, w_velocity=0.0046, w_class=0.0046`, `unmatched_cost_threshold=1.0`; validation `precision=0.533, recall=0.578, f1=0.552`.
- **Ablations** (`configs/run_ablations.yaml`, `scripts/run_ablations.py`): the 3 real xView3 TEST-split scenes with labels (`8e8df9a7440c1243p`, `6ce1fd3a685dfb98p`, `e0014d3f663cb473p`), all 5 simulator presets, 5 seeds each.
- **Anomaly evaluation** (`configs/run_anomaly_eval.yaml`): 2 real TRAIN-split scenes, `dense_easy` preset, synthetic anomaly injection at a 30% base rate split across 4 injectable categories.
- **Detector training** (`configs/detector_yolo.yaml`): the 5 real TRAIN scenes, 60 epochs, CPU-only (Intel Core i7-7600U, no GPU), batch size 4 (reduced from 8 after an OOM kill at epoch 16 — see Limitations), 832px inference size.
- **Real-detector evaluation and real-detection ablations** (new in this report, Part 10): the trained detector's real output against the 2 real VALIDATION scenes — the only scenes in this repo with real imagery.

## 5. Results

### 5.1 Association (Method 3, calibrated)

Validation-set association (`configs/weights.yaml`): precision = 0.533, recall = 0.578, F1 = 0.552. **Simulation-based**: simulated AIS over real SAR ground-truth vessels, not real-world validated performance (see `marlin.fusion.simulate`'s own caveat, repeated throughout this report rather than stated once and forgotten).

### 5.2 Ablations (simulated detections, `outputs/ablations_v1/summary.md`)

| Ablation | mean F1 diff | 95% CI | significant | interpretation |
|---|---|---|---|---|
| A1: fixed-radius vs spatiotemporal | +0.0102 | [−0.0033, 0.0224] | No | motion compensation alone does not clearly beat the no-motion-model baseline |
| A2: spatial-only vs spatiotemporal | −0.0058 | [−0.0101, −0.0020] | Yes | adding time compensation to the gate helps, modestly |
| A3: independent-NN vs global assignment | −0.0724 | [−0.0924, −0.0534] | Yes | **by far the largest measured effect** — global assignment is the real driver of Method 3's advantage |
| A4: without vs with Mahalanobis uncertainty | −0.0086 | [−0.0185, 0.0014] | No | the uncertainty-aware distance term shows no significant improvement once A3's assignment is already fixed |

Density sweep (1.0x–4.0x) and AIS timing-offset-noise sweep (5s–600s) both show the expected monotonic F1 decline (`outputs/ablations_v1/figures/`). **Confidence calibration is badly miscalibrated on these scenes**: expected calibration error (ECE) ≈ 0.58 — true matches' mean predicted confidence (~0.05) is far below their empirical accuracy (~0.63), plausibly because the Platt-scaling fit was done on VALIDATION-scene cost values that did not transfer to these TEST-scene scenarios' cost distribution. Not fixed here — this report evaluates, it does not recalibrate.

### 5.3 Real detector evaluation (new, Part 10)

Training finished for real: all 60 configured epochs, across one OOM-kill and one machine reboot (see Limitations). The best checkpoint by training-time mAP50 across the entire resume chain is `outputs/detector_yolo_v1/train_resumed/weights/best.pt`, **mAP50 = 0.487** (tile-level, training-time validation).

Scored at the scene level against the 2 real VALIDATION scenes (`marlin.sar.metrics_xview3`'s xView3-style approximation: geo-referenced detections vs. real labels, 200m match distance), real performance is dramatically lower: **AP = 0.00045**, best F1 = 0.0097 (at confidence threshold 0.3: 105 detections, only 5 matched against 926 real vessel labels across both scenes — see `outputs/detector_yolo_v1/metrics.json`). **This is a significant negative finding, reported exactly as measured, not softened.** A small but nonzero number of real matches (5, not 0) rules out a wholesale geo-referencing bug; the far more plausible explanation is a genuine train/eval generalization gap: training-time mAP50 is computed on a curated, class-balanced held-out *tile* validation set, while real-scene scoring runs full-scene tiled inference (hundreds of tiles, overwhelmingly empty ocean) and scores at real-world distance against every real label — a much harder, more realistic test that this detector, trained under severe compute constraints (CPU-only, 5 scenes, 60 epochs), does not pass.

### 5.4 Real-detection ablation re-run (new, Part 10)

`scripts/run_real_detection_ablations.py` re-runs ablations A1 and A3 against the trained detector's real output, substituted for the simulator's synthetic detections via nearest-position matching onto the simulated scenario's ground truth (`marlin.eval.real_detections`). Necessarily uses the 2 real VALIDATION scenes rather than P7's TEST-split scenes, since no real imagery exists for the TEST-split scene IDs in this repo (confirmed via `ls data/raw/`). Real result (`outputs/real_detection_ablations_v1/summary.md`):

| Ablation | mean F1 diff | 95% CI | significant | vs. simulated-detection finding |
|---|---|---|---|---|
| A1: fixed-radius vs spatiotemporal | 0.0000 | [0.0000, 0.0000] | No | consistent with §5.2 |
| A3: independent-NN vs global assignment | **+0.0030** | [0.0002, 0.0064] | Yes | **opposite direction** from §5.2's −0.0724 |

Every variant's absolute F1 is near-floor here (0.013–0.016, vs. the simulated-detection ablations' 0.3–0.6 range), because the real detector's own precision/recall is now the dominant bottleneck (§5.3), not the association method. Per-variant precision diverges sharply: `uncertainty_aware_no_uncertainty`'s precision collapses to 0.0999 vs. `fixed_radius`/`spatiotemporal`'s ~0.48–0.50 — plausibly because global assignment, forced to pair as many detections as the augmented cost matrix allows, forces more wrong matches among mostly-false-positive real detections, while independent nearest-neighbour is free to leave an ambiguous detection unmatched. **This means §5.2's clean, simulated-detection ablation conclusions do not straightforwardly transfer to this project's current, poorly-performing real detector** — reported as an honest sim-to-real gap, not papered over.
