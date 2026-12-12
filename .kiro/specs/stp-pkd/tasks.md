# Tasks — STP-PKD Implementation Roadmap

**Project:** Space-Time Prism Privileged Knowledge Distillation  
**Status:** Phase 0 (Pre-Implementation Task Lock)  
**Owner:** Kiro (Task Definition) / Antigravity (Implementation)

---

## Phase 0: Data ETL & 48-Hour Kinematic Feasibility Gate (Days 1-3)

### Task 0.1: Repository Bootstrap & Dependencies
**Owner:** Antigravity  
**Priority:** P0  
**Deliverables:**
- [ ] pyproject.toml with clean CPU-safe dependencies (numpy, pandas, pyarrow, scipy, pytest, pyyaml, haversine)
- [ ] requirements.txt (local dev) + requirements_colab.txt (adds mamba-ssm[cuda])
- [ ] .gitignore (data/raw/, data/processed/, runs/*/test_predictions.parquet, *.pt, __pycache__/)
- [ ] Directory structure: src/{data,metrics,models}/, tests/, configs/, scripts/, paper/, runs/
- [ ] README.md with dataset download instructions

**Acceptance Criteria:**
- `pip install -r requirements.txt` succeeds on CPU (without mamba-ssm)
- .gitignore correctly excludes data/raw/ and runs/ subdirectories

---

### Task 0.2: Deterministic 10-Macro-Category Mapper
**Owner:** Antigravity  
**Priority:** P0  
**File:** src/data/category_map.py  
**Deliverables:**
- [ ] Function `map_category(cat_name: str) -> int` returning {0=UNK, 1=Food, 2=Cafe, 3=Nightlife, 4=Arts, 5=Outdoors, 6=Shop, 7=Transport, 8=Professional, 9=Entertainment}
- [ ] Hardcoded deterministic mapping (no fuzzy matching, no external APIs)
- [ ] Log coverage % of rows mapped to categories 1-9 (target ≥90%)

**Acceptance Criteria:**
- Same input string always returns same category ID
- Category 0 (UNK) is fallback for unmapped strings

---

### Task 0.3: Raw Data ETL Pipeline
**Owner:** Antigravity  
**Priority:** P0  
**File:** src/data/etl.py  
**Deliverables:**
- [ ] Parse raw Foursquare NYC/TKY (tab-separated, latin-1 encoding) → unified schema
- [ ] Parse raw Gowalla (tab-separated, ISO UTC time) → bbox filter [32.5,42.0] lat, [-124.5,-114.0] lon
- [ ] Coordinate sanity checks (drop NaN, (0,0), |lat|>90, |lon|>180)
- [ ] Sort by (user_id ASC, ts_utc ASC)
- [ ] Consecutive duplicate collapse (same POI within 6h → keep earliest timestamp)
- [ ] Session segmentation (gap > 6h starts new trajectory)
- [ ] GPS teleport removal (split at hops > 120 km/h, computed via Haversine)
- [ ] Trip duration & length filter (L ≥ 5, B ∈ [1800s, 64800s], ≥3 distinct POIs)
- [ ] No-stitch k-core POI filtering (drop entire trajectory if any POI outside vocab)
- [ ] Strict user-disjoint splits (70% train / 10% val / 20% test users, stratified by traj count, seed=2026)
- [ ] Cold-POI handling (drop val/test trajectories with unseen POIs, log count)
- [ ] Save: {train,val,test}.parquet, poi_table.parquet, etl_report.json (with before/after counts)

**Acceptance Criteria:**
- etl_report.json logs exact row counts at each step
- Assert train_users ∩ val_users = ∅, train_users ∩ test_users = ∅
- Assert n_test ≥ 500 for each city
- Assert no trajectory has hop speed > 120 km/h

---

### Task 0.4: Train-Only Kinematic Calibration
**Owner:** Antigravity  
**Priority:** P0  
**File:** src/data/calibration.py  
**Deliverables:**
- [ ] Compute train-only hop speeds v_i = d_i / (Δt_i / 3600) over non-zero spatial hops (d_i ≥ 0.05 km)
- [ ] Extract quantiles: v_p50_kmh (50th), v_ref_kmh (75th), v_cap_kmh (95th, clipped [15.0, 80.0])
- [ ] Extract tau_hop_p10_sec (10th percentile train Δt_i)
- [ ] Extract tau_cat_p25_sec[c] (25th percentile train Δt_i from category c)
- [ ] Extract d_max_km (99th percentile pairwise POI distance in poi_table.parquet)
- [ ] Save calibration.json
- [ ] Compute query tightness η(Q) = [d(l_s, l_e) / v_ref + (N-1) * tau_hop_p10] / B
- [ ] Stratify test.parquet into η(Q) quartiles (Loose/Moderate/Tight)

**Acceptance Criteria:**
- Zero test leakage: all constants computed STRICTLY from train.parquet
- calibration.json contains all required fields
- test.parquet has 'tightness_eta' column and 'tightness_stratum' label

---

### Task 0.5: PyTorch Dataset with Explicit Padding Masks
**Owner:** Antigravity  
**Priority:** P0  
**File:** src/data/dataset.py  
**Deliverables:**
- [ ] Class `TripDataset(Dataset)` loading {train,val,test}.parquet + calibration.json
- [ ] Custom collate_fn with explicit pad masking (PAD token = 0)
- [ ] Batch tensors: poi_ids [B,L], cat_ids [B,L], lats [B,L], lons [B,L], ts_utc [B,L], dt_sec [B,L-1], hop_dist_km [B,L-1], mask [B,L], query_dict
- [ ] query_dict: {l_s, t_s, l_e, t_e, N, B, od_dist_km, eta, local_hour_s, local_hour_e, dow}

**Acceptance Criteria:**
- DataLoader iterates without errors
- mask tensor correctly identifies padded positions
- Privileged features (dt_sec, hop_dist_km) have length L-1

---

### Task 0.6: Route Metrics Implementation
**Owner:** Antigravity  
**Priority:** P0  
**File:** src/metrics/route_metrics.py  
**Deliverables:**
- [ ] `inner_f1(pred, gold)` using multiset Counter on seq[1:-1]
- [ ] `inner_pairs_f1(pred, gold)` using ordered index-pair multisets on seq[1:-1]
- [ ] `cat_inner_f1(pred_cats, gold_cats)` applying inner_f1 to category sequences
- [ ] `rep(pred)` returning 1 - len(set(pred)) / len(pred)
- [ ] `appendix_full_f1(pred, gold)` using multiset Counter on full seq[0:] (logged with 'appendix_' prefix)

**Acceptance Criteria:**
- Test case: pred=[A,X,X,B] vs gold=[A,X,Y,B] returns inner_f1=0.5 (1/2), not 1.0
- Test case: pred=[A,Y,X,B] vs gold=[A,X,Y,B] returns inner_pairs_f1=0.0 (complete reversal)

---

### Task 0.7: Kinematic Metrics Implementation
**Owner:** Antigravity  
**Priority:** P0  
**File:** src/metrics/kinematic_metrics.py  
**Deliverables:**
- [ ] `haversine(lat1, lon1, lat2, lon2)` returning distance in km
- [ ] `pvr_kin(pred_route, query, calib)` checking D_hat / v_ref + (N-2) * tau_hop_p10 > B
- [ ] `pvr_act(pred_route, pred_cats, query, calib)` adding category dwell floors (when has_categories=True)
- [ ] `pvr_strict(pred_route, query, calib)` checking D_hat / v_cap > B
- [ ] `time_mae(pred_times, gold_times)` computing MAE on seq[1:-1] in minutes
- [ ] `constant_velocity_interpolation(pred_route, query)` for clock-free baseline time imputation
- [ ] `log_detour_mae(pred_route, gold_route, query)`

**Acceptance Criteria:**
- Ground-truth PVR-Strict < 5% and PVR-Kin ≤ 15% on val.parquet (sanity check)

---

### Task 0.8: Statistical Testing Protocol
**Owner:** Antigravity  
**Priority:** P0  
**File:** src/metrics/stats.py  
**Deliverables:**
- [ ] `paired_bootstrap_test(model_scores, baseline_scores, n_bootstrap=10000, seed=2026)` returning (ci_low, ci_high, p_value)
- [ ] `welch_t_test(scores_a, scores_b)` for stratum comparisons
- [ ] `kruskal_wallis_test(groups_dict)` for Gate 0 category dwell H-test

**Acceptance Criteria:**
- Bootstrap resampling is deterministic with fixed seed
- Returns exact 95% CI and two-sided p-value

---

### Task 0.9: Mandatory Invariant Tests
**Owner:** Kiro  
**Priority:** P0  
**File:** tests/test_invariants.py  
**Deliverables:**
- [ ] `test_metrics_endpoint_exclusion()` verifying Inner-F1 uses seq[1:-1] only
- [ ] `test_metrics_multiset_safety()` verifying duplicate-POI exploit blocked
- [ ] `test_student_no_leak()` asserting Student forward receives NO intermediate POIs/times
- [ ] `test_zero_init_prism_parity()` checking epoch-0 Stage 2 logits match frozen Stage 1 within 1e-5
- [ ] `test_pvr_calibration_sanity()` checking ground-truth PVR-Strict < 5%, PVR-Kin ≤ 15%
- [ ] `test_user_disjoint_splits()` asserting train_users ∩ test_users = ∅
- [ ] `test_dirty_manifest_rejection()` asserting pipeline rejects is_dirty=true runs
- [ ] `test_gowalla_category_free_mode()` asserting gowalla_ca has cat_id=0, τ̄_c → τ̄_global

**Acceptance Criteria:**
- All 8 tests pass with 0 failures
- Tests use synthetic mini-fixtures (no GPU/data dependency)
- Optional data-path hook for verifying real processed Parquets once ETL runs

---

### Task 0.10: Gate 0 Kinematic Feasibility Audit Script
**Owner:** Antigravity  
**Priority:** P0  
**File:** scripts/phase0_kinematic_gate.py  
**Deliverables:**
- [ ] Load train.parquet per city
- [ ] Run Kruskal-Wallis H-test on train Δt_i grouped by category c ∈ {1..9}
- [ ] Compute max_median / min_median ratio
- [ ] Train 3-seed EKD-Trip + Cat baseline (seeds 42, 123, 777)
- [ ] Compute baseline PVR on Tight-Budget queries (top quartile η(Q))
- [ ] Compute baseline Inner-F1 degradation between Loose and Tight strata (Welch t-test)
- [ ] Check n_test ≥ 500 and baseline Inner-F1 ≥ 0.15
- [ ] Save gate0_results.json with pass/fail flags

**Gate 0 Pass Criteria (ALL 3 MUST PASS):**
1. Category dwell H-test: p < 0.001 AND max/min ratio ≥ 1.5× in ≥2 cities
2. Baseline PVR ≥ 15% on Tight OR Inner-F1 degradation Δ ≥ 0.05 (p < 0.01)
3. Each city: n_test ≥ 500 AND EKD-Trip + Cat Inner-F1 ≥ 0.15

**Acceptance Criteria:**
- gate0_results.json clearly logs pass/fail for each criterion
- If any criterion fails, script prints contingency plan from docs/01_RESEARCH_PRD.md

---

## Phase 1: Full Baseline Suite (Weeks 1-2)

### Task 1.1: Shared Embedding Module
**Owner:** Antigravity  
**Priority:** P1  
**File:** src/models/embeddings.py  
**Deliverables:**
- [ ] Class `CheckInEmbedding(nn.Module)` with POI, category, cyclic time, OD distance features
- [ ] Output: [B, L, D_emb] where D_emb = D_poi + D_cat + 4 (time) + 2 (OD)
- [ ] Mode switch: has_categories=False → zero category embeddings (for gowalla_ca)

**Acceptance Criteria:**
- Forward pass with mock data succeeds
- has_categories=False correctly zeros out category component

---

### Task 1.2: BiMamba Backbone Wrapper
**Owner:** Antigravity  
**Priority:** P1  
**File:** src/models/backbone.py  
**Deliverables:**
- [ ] Class `BiMambaWrapper(nn.Module)` with mamba_ssm (CUDA) primary + nn.LSTM (CPU) fallback
- [ ] Input: [B, L, D_emb], Output: [B, L, D_hidden]
- [ ] Explicit device detection: use LSTM if mamba_ssm import fails or CUDA unavailable

**Acceptance Criteria:**
- Forward pass on CPU uses LSTM without errors
- Forward pass on CUDA uses mamba_ssm (if available)

---

### Task 1.3: EKD-Trip Baseline Suite
**Owner:** Antigravity  
**Priority:** P1  
**File:** src/models/ekd_baseline.py  
**Deliverables:**
- [ ] Class `EKDTrip(nn.Module)` with Trajectory Teacher + Query Student + Autoregressive Decoder
- [ ] Variant: `EKDTripCat(EKDTrip)` adding category embeddings
- [ ] Variant: `EKDTripStaticEllipse(EKDTripCat)` with post-hoc static Hägerstrand ellipse mask at inference

**Acceptance Criteria:**
- All 3 variants train without errors
- EKDTripStaticEllipse correctly rejects candidate POI if distance violates ellipse

---

### Task 1.4: Other Neural Baselines
**Owner:** Antigravity  
**Priority:** P1  
**File:** src/models/baselines_other.py  
**Deliverables:**
- [ ] Class `MatTrip(nn.Module)` (Bi-LSTM + attention)
- [ ] Class `DeepTrip(nn.Module)`
- [ ] Class `ARTrip(nn.Module)`
- [ ] Class `BertTrip(nn.Module)`
- [ ] Heuristic functions: `most_frequent_inner()`, `category_popularity()`, `first_order_markov()`

**Acceptance Criteria:**
- All baselines train and infer without errors
- Heuristics return valid POI sequences

---

### Task 1.5: Training CLI Entrypoint
**Owner:** Antigravity  
**Priority:** P1  
**File:** src/train.py  
**Deliverables:**
- [ ] CLI: `python -m src.train --config configs/ekd_cat_fsq_nyc.yaml --seed 42`
- [ ] Load config YAML (model, dataset, hyperparams)
- [ ] Deterministic seeding (torch, numpy, random)
- [ ] Two-stage training loop (Stage 1 distillation, Stage 2 generation)
- [ ] Epoch-level checkpoint save to Google Drive (every 5 epochs)
- [ ] Resume from checkpoint if exists
- [ ] Save best.pt by validation metric

**Acceptance Criteria:**
- Training runs end-to-end without errors
- Checkpoint resume works correctly

---

### Task 1.6: Manifest Writer & Test Predictions Saver
**Owner:** Antigravity  
**Priority:** P1  
**File:** src/train.py (extended)  
**Deliverables:**
- [ ] At end of training, evaluate on test.parquet
- [ ] Compute all metrics (Inner-F1, PVR, Time-MAE, etc.) overall + stratified by tightness
- [ ] Save manifest.json with git_sha, is_dirty, config_sha256, dataset_sha256, seed, metrics
- [ ] Save test_predictions.parquet with trip_id, pred_poi_ids, pred_times, gold_poi_ids, gold_times, per-trip metrics

**Acceptance Criteria:**
- manifest.json schema matches docs/04_LEDGER_AND_PAPER_BLUEPRINT.md
- test_predictions.parquet enables deterministic paired bootstrap recomputation

---

### Task 1.7: Baseline Training Runs (3 Seeds, 3 Cities)
**Owner:** Antigravity  
**Priority:** P1  
**Deliverables:**
- [ ] Run all 10 baselines × 3 cities × 5 seeds (42, 123, 777, 1024, 2026) on Colab T4/L4
- [ ] Save manifest.json + test_predictions.parquet for each run to runs/<run_id>/
- [ ] Verify all runs have is_dirty=false

**Gate 1 Pass Criteria:**
- Zero dirty runs
- Every baseline passes pytest tests/test_invariants.py
- EKD-Trip + Cat and EKD-Trip + Static Ellipse baselines locked in ledger

---

## Phase 2: STP-PKD Implementation & Main Runs (Weeks 3-4)

### Task 2.1: Dual-Stream Privileged Teacher
**Owner:** Antigravity  
**Priority:** P2  
**File:** src/models/stp_pkd.py  
**Deliverables:**
- [ ] Class `DualStreamTeacher(nn.Module)` with Teacher Geo + Teacher Kin encoders
- [ ] Input: CheckInEmbedding + dt_sec + hop_dist_km (privileged)
- [ ] Output: h_T = [h_T^geo || h_T^kin] ∈ [B, 2*D_hidden], ℓ2-normalized

**Acceptance Criteria:**
- Forward pass with mock privileged data succeeds
- Output embeddings are unit-normalized

---

### Task 2.2: Query Student Encoder
**Owner:** Antigravity  
**Priority:** P2  
**File:** src/models/stp_pkd.py (extended)  
**Deliverables:**
- [ ] Class `QueryStudent(nn.Module)` with Student Geo + Student Kin encoders
- [ ] Input: QueryEmbedding(l_s, l_e, N, B, v_min, eta, time_context) — NO intermediate POIs/times
- [ ] Output: h_Q = [h_Q^geo || h_Q^kin] ∈ [B, 2*D_hidden], ℓ2-normalized
- [ ] Assert: NO dt_sec, hop_dist_km, or intermediate POIs in forward pass

**Acceptance Criteria:**
- passes test_student_no_leak() invariant test
- Output embeddings are unit-normalized

---

### Task 2.3: Manifold-Preserving Distillation Loss
**Owner:** Antigravity  
**Priority:** P2  
**File:** src/models/stp_pkd.py (extended)  
**Deliverables:**
- [ ] Function `infonce_loss(h_Q, h_T, temperature=0.07)` using in-batch negatives
- [ ] Function `cosine_distance_loss(h_Q, h_T)` returning 1 - cos(h_Q, h_T)
- [ ] Combined: L_stage1 = L_infonce + λ_cos * L_cosine

**Acceptance Criteria:**
- InfoNCE correctly uses in-batch negatives
- Loss decreases during Stage 1 training

---

### Task 2.4: ST Trip Generator with Internal Clock & Soft Prism
**Owner:** Antigravity  
**Priority:** P2  
**File:** src/models/stp_pkd.py (extended)  
**Deliverables:**
- [ ] Class `STTripGenerator(nn.Module)` with autoregressive decoder + attention over frozen h_Q
- [ ] Internal Clock Head: log-normal inter-checkin time prediction
- [ ] Learned Category Dwell Floors: τ̄_c ∈ [0, 3600s] per category (or single τ̄_global for gowalla_ca)
- [ ] Soft Nested Prism Potential: α_prism (zero-initialized) × sum(δ_i^2) where δ_i = max(0, cumulative_deficit)
- [ ] Combined logits: logit_final = logit_base - E_prism

**Acceptance Criteria:**
- passes test_zero_init_prism_parity() at epoch 0 Stage 2
- α_prism correctly initializes to 0.0
- gowalla_ca mode collapses τ̄_c → τ̄_global

---

### Task 2.5: STP-PKD Training Runs (5 Seeds, 3 Cities)
**Owner:** Antigravity  
**Priority:** P2  
**Deliverables:**
- [ ] Run STP-PKD × 3 cities × 5 seeds (42, 123, 777, 1024, 2026) on Colab T4/L4
- [ ] Save manifest.json + test_predictions.parquet for each run

**Gate 2 Pass Criteria (Primary Publishability Bar):**
- PVR reduction ≥ 30% on Tight-Budget queries vs. EKD-Trip + Cat (paired bootstrap p < 0.05)
- Statistically significant reduction vs. EKD-Trip + Static Ellipse (p < 0.05)
- Time-MAE reduction significant vs. constant-velocity interpolation (p < 0.05)
- Inner-F1 and Inner-Pairs-F1 match or improve vs. EKD-Trip + Cat (no accuracy trade-off)

---

## Phase 3: Surgical Ablations & Sensitivity (Week 5)

### Task 3.1: Ablation Variants
**Owner:** Antigravity  
**Priority:** P3  
**Deliverables:**
- [ ] Variant 1: w/o Kinematic Teacher (Student Kin encoder removed)
- [ ] Variant 2: w/o Soft Nested Prism (α_prism frozen at 0.0)
- [ ] Variant 3: w/o Category Dwell Floors (τ̄_c removed from deficit formula)
- [ ] Variant 4: MSE instead of InfoNCE (replace InfoNCE with Euclidean MSE)
- [ ] Variant 5: 4-Class TMPH instead of Continuous KinAux (discrete travel mode classifier)
- [ ] Run all 5 variants × 3 cities × 5 seeds

**Gate 3 Pass Criteria:**
- Every retained module shows positive marginal value on ≥1 primary axis
- Neutral/harmful components pruned and model simplified

---

### Task 3.2: Hyperparameter Sensitivity Sweep
**Owner:** Antigravity  
**Priority:** P3  
**Deliverables:**
- [ ] Sweep InfoNCE temperature: τ ∈ {0.05, 0.07, 0.10}
- [ ] Sweep v_ref calibration: 70th, 75th, 80th percentile
- [ ] Log sensitivity in appendix table

---

### Task 3.3: Qualitative Case Studies
**Owner:** Antigravity  
**Priority:** P3  
**Deliverables:**
- [ ] Select 3 Tight-Budget trips per city (manual review)
- [ ] Generate spatial map visualizations: ground-truth vs. EKD-Trip + Cat vs. STP-PKD
- [ ] Annotate prism violations and intermediate POI errors
- [ ] Save high-res PDFs for paper figures

---

## Phase 4: Automated Artifacts & Manuscript (Weeks 6-7)

### Task 4.1: LaTeX Table Builder
**Owner:** Kiro  
**Priority:** P4  
**File:** scripts/build_latex_tables.py  
**Deliverables:**
- [ ] Load all runs/*/manifest.json files
- [ ] Group by model, city, metric
- [ ] Compute 5-seed mean, std, paired bootstrap 95% CI
- [ ] Generate LaTeX tables for Table 2 (main results), Table 3 (static ellipse comparison), Table 4 (ablations)
- [ ] Save to paper/tables/*.tex

**Acceptance Criteria:**
- Zero manual transcription of numbers
- Tables compile in LaTeX without errors

---

### Task 4.2: Figure Generator
**Owner:** Kiro  
**Priority:** P4  
**File:** scripts/build_figures.py  
**Deliverables:**
- [ ] Figure 1: PVR vs. η(Q) tightness stratification (line plot)
- [ ] Figure 2: Inner-F1 vs. η(Q) tightness stratification (line plot)
- [ ] Figure 3: Ablation marginal effects (bar chart)
- [ ] Figure 4: Time-MAE distribution (violin plot)
- [ ] Figure 5-7: Spatial case study maps (scatter + route overlay)
- [ ] Save 300-DPI vector PDFs to paper/figures/

**Acceptance Criteria:**
- All figures compile from manifest.json + test_predictions.parquet
- Figures are publication-quality (legible axis labels, colorblind-safe palette)

---

### Task 4.3: First-Draft Manuscript
**Owner:** Kiro  
**Priority:** P4  
**File:** paper/main.tex  
**Deliverables:**
- [ ] ACM acmart LaTeX template (sigconf format)
- [ ] Sections: Abstract, Introduction, Related Work, Problem Formulation, Method, Experiments, Results, Ablation, Discussion, Conclusion
- [ ] All numbers auto-compiled from tables/*.tex and figures/*.pdf
- [ ] Zero manual number transcription

**Gate 4 Pass Criteria:**
- 100% of tables/figures compile programmatically from manifest.json
- Manuscript compiles without LaTeX errors
- Ready for internal review before submission

---

## Task Status Legend
- [ ] Not Started
- [~] In Progress
- [x] Complete
- [!] Blocked (requires upstream task)

---

## Critical Path Dependencies
```
Task 0.1 (Bootstrap)
  ├─► Task 0.2 (Category Mapper)
  ├─► Task 0.3 (ETL Pipeline)
  │     └─► Task 0.4 (Calibration)
  │           └─► Task 0.5 (PyTorch Dataset)
  ├─► Task 0.6 (Route Metrics)
  ├─► Task 0.7 (Kinematic Metrics)
  ├─► Task 0.8 (Statistical Tests)
  └─► Task 0.9 (Invariant Tests)
        └─► Task 0.10 (Gate 0 Script) ◄─── MUST PASS BEFORE PHASE 2
              │
              └─► Task 1.1-1.7 (Phase 1 Baselines)
                    └─► Gate 1 Pass
                          └─► Task 2.1-2.5 (Phase 2 STP-PKD)
                                └─► Gate 2 Pass
                                      └─► Task 3.1-3.3 (Phase 3 Ablations)
                                            └─► Gate 3 Pass
                                                  └─► Task 4.1-4.3 (Phase 4 Manuscript)
                                                        └─► Gate 4 Pass → SUBMISSION
```

---

## Notes for Antigravity
- **NEVER modify tests/test_invariants.py to make a failing test pass**
- **NEVER alter metric definitions in src/metrics/ without updating docs/02_DATA_AND_METRICS_SPEC.md**
- **ALL training runs MUST save manifest.json with is_dirty flag**
- **If Gate 0 fails, STOP and diagnose root cause before implementing STP-PKD**
