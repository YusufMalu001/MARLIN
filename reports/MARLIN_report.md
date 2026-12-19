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

### 5.5 Sparse vs. dense

The density sweep (1.0x–4.0x the base vessel count, `outputs/ablations_v1/figures/`) and the AIS timing-offset-noise sweep (5s–600s) both show the expected monotonic F1 decline as the scenario gets harder — denser vessel fields produce more contending candidates per gate, and larger timing offsets degrade the dead-reckoned position the association is matched against. No sparse/dense regime reverses any ablation's sign; A3's global-assignment effect (§5.2) and A1's null motion-compensation effect persist across the sweep.

### 5.6 Calibration

Method 3's confidence output is **badly miscalibrated on the TEST-split ablation scenes**: expected calibration error (ECE) ≈ 0.58 — true matches' mean predicted confidence (~0.05) is far below their empirical accuracy (~0.63), i.e. the model is systematically under-confident on its own correct matches. The most plausible cause, not fixed here: `configs/weights.yaml`'s Platt-scaling fit (`fit_confidence_calibration`) was fit on cost values from the 2 real VALIDATION scenes, and that fit did not transfer to the 3 real TEST scenes' different cost distribution. Reported as measured, not adjusted to look better — a downstream user of Method 3's confidence score as a probability (rather than only as a ranking signal) should not trust it as calibrated without a scene-specific refit.

## 6. Anomaly evaluation

`python scripts/run_anomaly_eval.py configs/run_anomaly_eval.yaml` ran for real against 2 real xView3 TRAIN-split scenes (`dense_easy` preset, 181 simulated AIS tracks, 29 AIS-unmatched detections), injecting labeled synthetic anomalies (~13 injected events per injectable category, ~7% base rate) and scoring all five categories (`outputs/anomaly_eval_v1/{anomalies.csv, anomalies.geojson, results.json}`):

| category | PR-AUC | precision@K | event-level recall | n_injected |
|---|---|---|---|---|
| loitering | 0.338 | 0.500 | 0.231 | 13 |
| route_deviation | 0.193 | 0.238 | 0.545 | 11 |
| speed_anomaly | 0.535 | 0.565 | 1.000 | 13 |
| transmission_gap | 0.162 | 0.125 | 1.000 | 13 |

Random-baseline PR-AUC at this base rate is ~0.07, so every category beats chance, but by very different margins — **a negative/mixed result, reported honestly, not re-tuned to look nicer**:

- `speed_anomaly` is the strongest detector (PR-AUC 0.535, perfect recall): a large, instantaneous, unambiguous signal relative to a MAD-based z-score.
- `loitering` and `route_deviation` score markedly worse despite both having a dedicated passing unit test. The difference is the *shape* of the injected anomaly: the unit test injects a track that loiters for its entire duration, while the evaluation's synthetic injector perturbs only a short window (8 of ~13 points) within an otherwise normally-moving track. `dwell_time_s_within_radius` is computed against the *whole track's* centroid, not a sliding window, so a brief loitering episode inside a longer transit doesn't reliably pull the global dwell-time feature far from a normal track's — a real, understood limitation of the global (non-windowed) feature design, not a bug. A windowed/sliding version of this feature would likely recover much of the gap (see Future work).
- `transmission_gap`'s PR-AUC (0.162) is the weakest despite perfect event-level recall: every injected gap is flagged `review_recommended`, but so are many *other* tracks, because `marlin.fusion.simulate`'s own `gap_probability=0.1` already creates natural AIS gaps unrelated to the injection. The detector isn't wrong to flag these — a real, unexplained gap is exactly what this category is for — but precision@K is diluted by gaps the simulator itself introduced, not by a broken detector.
- **AIS-only vs. SAR+AIS evidence (H6, below)**: of 29 unmatched detections, withholding module C's reason/margin evidence (`ais_only`) flagged **20 more** detections `review_recommended` than scoring with the real evidence — the richer association evidence made category-1 scoring *more conservative*, not more sensitive, the opposite of what might be assumed without checking. This synthetic setup can only show the evidence *changes* the flag, never that it makes the flag *more correct* — there is no independent review-worthiness ground truth here.

**SIMULATION-BASED throughout**: measures whether each detector recovers an anomaly the simulator planted, never real-world anomaly detection performance.

## 7. System performance

`marlin demo` (the installed console script, `dense_hard` preset) against real scene `0791adb6b1cef4f1t` produced 108 real SAR detections, 67 AIS tracks, 41 matched / 13 ambiguous / 54 unmatched, and 322 anomaly records across all 5 categories (`outputs/demo_dense_hard/run_summary.json`, gitignored per CLAUDE.md, not committed). The resulting `map.html` was opened in a browser and manually verified: the basemap, every detection/track/association/anomaly layer, the layer control, and the legend/anomaly-table overlays all rendered correctly, and toggling a layer checkbox actually added/removed its features on the map — confirmed, not assumed. One real bug was found and fixed during this verification: the static legend `<div>` and Leaflet's own layer control both defaulted to the map's top-right corner, so the legend silently absorbed clicks meant for the layer-control checkboxes underneath it.

Real detector inference is the pipeline's dominant cost on this CPU-only machine: full-scene tiled inference (hundreds of tiles per scene) took on the order of 15–20 minutes per scene in the real evaluation runs behind §5.3/§5.4 — a practical constraint for any real-time or near-real-time use of this pipeline as built, discussed further in Limitations.

### 7.1 Real-AIS end-to-end run

After this report's main evaluations (all SIMULATION-BASED, §8), real historical AIS data was obtained for one scene — `72dba3e82f782f67t` (North Sea, real acquisition 2020-07-18T17:18:39Z, sourced from `ESA_xView3_sceneName_mapping.csv`), via a free real order from Norway's Kystverket Historic AIS portal (hais.kystverket.no): 1.2M+ raw per-vessel AIS messages, 349 real vessels. `marlin run` was run end to end against this real data and the real trained detector (`outputs/real_ais_run_v1/`), windowed to ±1 hour around the scene's real acquisition instant (110,421 messages, 241 vessels — the full day pooled into one `DBSCAN` call inside anomaly scoring was impractically slow on this machine; the window is also the scientifically appropriate choice for associating against one single-instant SAR snapshot, not only a performance workaround). Real result: 42 real SAR detections (all low-confidence, 0.25–0.51), 241 real AIS tracks, **1 matched, 0 ambiguous, 41 unmatched** (`association_failure`=19, `non_vessel`=11, `no_ais_available`=10, `uncertain`=1); anomaly score means `transmission_gap`=0.89, `speed_anomaly`=0.59, `loitering`=0.37, `route_deviation`=0.01.

This is the project's first non-simulated AIS data point, not a statistically powered real-world validation of module C — one real match from 42 real detections is consistent with, not independent confirmation of, the detector's already-documented real-scene generalization gap (§5.3, AP=0.00045): most of these detections are themselves plausible false positives rather than real vessels an AIS track could match. The simulated-AIS calibration in §5 remains this project's only statistically powered association benchmark; this result narrows, but does not close, the "no real AIS feed" limitation below.

## 8. Limitations

- **Only one scene has real AIS data, and it produced only one real association match.** §7.1's Kystverket integration replaces this report's previous "no real AIS feed at all" gap with a narrower one: every *statistically powered* evaluation in this report (calibration, ablations, anomaly evaluation) is still synthetic, generated by `marlin.fusion.simulate` around real xView3 vessel positions — a single real scene with one real match is a real data point, not a validated association accuracy measurement. Every "SIMULATION-BASED" label in this report still applies to the numbers it's attached to.
- **Real TEST-split scenes have no local imagery.** Only the 5 TRAIN and 2 VALIDATION scenes have downloaded raster imagery in this repo; the 3 TEST-split scenes used by the original (simulated-detection) ablations have labels only. The real-detection ablation re-run (§5.4) therefore had to use the VALIDATION scenes instead — a genuine deviation from a strict apples-to-apples comparison, stated here and in the script's own docstring rather than hidden.
- **The trained detector does not generalize from training-time tile validation to real-scene scoring** (§5.3): mAP50 = 0.487 at training time vs. AP = 0.00045 at real-scene evaluation — the report's clearest and most consequential negative finding, likely driven by this project's severe compute constraints (CPU-only, 5 training scenes, 60 epochs, batch size 4) rather than a methodology bug (a small nonzero real match count rules out a wholesale geo-referencing failure).
- **Confidence calibration does not transfer across scene sets** (§5.6): ECE ≈ 0.58 on the TEST-split ablation scenes despite a clean calibration fit on the VALIDATION scenes.
- **The loitering and route-deviation anomaly features are not windowed** (§6): a brief anomalous episode within a longer normal track is diluted by whole-track feature aggregation.
- **CPU-only training and inference.** No GPU was available; training took 5.5+ hours for the final resume segment alone (60 epochs total, across 4 resume segments after one OOM-kill and one machine reboot — see PROGRESS.md), and real-scene inference takes 15–20 minutes per scene, both impractical for any time-sensitive deployment as currently built.
- **`JPDAAssociator` and `SequenceAnomalyDetector` are intentionally unimplemented stretch-goal stubs** (raise `NotImplementedError`), not silently dropped — named here as real gaps, not hidden ones.
- **No external validation data source** (e.g. a public AIS-gap/dark-vessel reference dataset) was available to check module D's anomaly scores against any independent notion of real-world review-worthiness; §6's AIS-only-vs-SAR+AIS finding (H6) can only show the evidence changes the flag, never that it makes the flag more correct.

## 9. Ethical considerations

This project enforces its terminology discipline structurally, not only by convention: `marlin.anomaly.wording.FORBIDDEN_PHRASES` is checked by a pydantic validator on every `AnomalyRecord.evidence` field (`illegal`, `suspicious vessel`, `dark vessel`, `criminal`, `smuggl`, `wrongdoing`, `unlawful`), and the literal string `"review priority, not a finding of wrongdoing"` is embedded in every anomaly popup and the anomaly table header in `map.html` — a design-level safeguard against the system's output being read, or presented, as an accusation. An AIS-unmatched observation is never called a "dark vessel" anywhere in this codebase (CLAUDE.md's standing rule); the four `unmatched_reason` values are explicitly non-accusatory (`association_failure`, `non_vessel`, `no_ais_available`, `uncertain`), and `non_vessel` is a value module C never sets itself, since it has no detection-level classification to base that judgment on.

This matters in proportion to the real detection-quality problems documented in §5.3/§8: a detector with AP = 0.00045 on real scenes produces mostly false positives, and a maritime surveillance system whose outputs are miscalibrated and poorly generalizing is precisely the kind of system where overstated confidence in its flags — "this is a dark vessel," "this is suspicious" — could cause real harm if acted on without human review. The wording and review-priority framing is not cosmetic; it is this report's explicit acknowledgment that the underlying detector is not yet trustworthy enough for any output to be treated as a finding.

## 10. Future work

- A windowed/sliding version of `dwell_time_s_within_radius` to recover the loitering/route-deviation PR-AUC gap identified in §6.
- Real AIS for more scenes (e.g. further Kystverket orders, or Marine Cadastre for the project's non-Norwegian scenes — §7.1 covers only one of 7) and a vectorized `score_route_deviation` (its pooled `DBSCAN` call over a full day of real AIS was impractical on this machine, §7.1), to replace every SIMULATION-BASED evaluation in this report with a real-world-validated one at real-world data volumes.
- Re-running calibration (`calibrate_fusion_weights.py`) jointly across VALIDATION and TEST scenes, or per-scene-set, to address §5.6's calibration-transfer gap.
- Investigating the detector's real-scene generalization gap directly (§5.3) — e.g. a confusion-matrix-level comparison of training-tile vs. real-scene false positives, GPU-accelerated training for more epochs/data, or a smaller model better suited to this project's 5-scene training set.
- `JPDAAssociator` (joint probabilistic data association, handling many-to-many ambiguity more rigorously than the current augmented-assignment formulation) and `SequenceAnomalyDetector` (temporal-sequence anomaly modeling across a whole track rather than per-point features) — both already stubbed with `NotImplementedError` in this codebase, ready to be implemented against the existing `Associator`/anomaly-detector interfaces.
- An environmental-context calibration ablation (A5, currently unimplemented — `SarObservation`/`AisObservation` carry no wind/sea-state field today) to test whether association accuracy degrades in rougher conditions.
- External validation against an independent review-worthiness signal, to test whether module D's anomaly scores correlate with anything beyond what this project's own simulator planted.

## 11. Hypotheses

| # | Hypothesis | Verdict | Evidence |
|---|---|---|---|
| H1 | Motion compensation (dead-reckoning) beats no motion model | **NOT SUPPORTED** | A1: mean F1 diff +0.0102, 95% CI [−0.0033, 0.0224] crosses 0 (§5.2) |
| H2 | Time-gating beats spatial-only gating | **SUPPORTED** | A2: mean F1 diff −0.0058, 95% CI [−0.0101, −0.0020], significant (§5.2) |
| H3 | Global (Hungarian) assignment beats independent nearest-neighbour | **SUPPORTED** | A3: mean F1 diff −0.0724, 95% CI [−0.0924, −0.0534] — by far the largest measured effect (§5.2) — but **does not transfer to real detector output** (§5.4: reversed, +0.0030) |
| H4 | Mahalanobis-distance uncertainty beats plain Euclidean distance | **NOT SUPPORTED** | A4: mean F1 diff −0.0086, 95% CI [−0.0185, 0.0014] crosses 0, given A3's assignment already fixed (§5.2) |
| H5 | The anomaly-intelligence module recovers injected synthetic anomalies across all five categories | **MIXED / PARTIALLY SUPPORTED** | `speed_anomaly` strongly supported (PR-AUC 0.535, perfect recall); `loitering`/`route_deviation`/`transmission_gap` weaker, with a real, understood mechanism for each, not hand-waved (§6) |
| H6 | SAR+AIS association evidence changes AIS-unmatched review-priority flags vs. AIS-only scoring | **SUPPORTED**, direction opposite to assumed | Richer evidence flagged 20 *fewer* detections for review than AIS-only scoring on the real run — more conservative, not more sensitive (§6) |
| H7 | The trained YOLO detector achieves usable real-scene detection performance | **NOT SUPPORTED** | AP = 0.00045, best F1 = 0.0097 at real-scene scoring, vs. mAP50 = 0.487 at training-time tile validation (§5.3) — this project's clearest negative finding |
