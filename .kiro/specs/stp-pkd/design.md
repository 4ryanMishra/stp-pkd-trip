# Design — STP-PKD Architecture & Implementation Blueprint

**Project:** Space-Time Prism Privileged Knowledge Distillation  
**Status:** Phase 0 Architecture Lock  
**Owner:** Kiro (Spec Architect)

---

## 1. System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        STP-PKD SYSTEM                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌────────────────┐    ┌──────────────────┐   ┌─────────────────┐  │
│  │   Raw Data     │───▶│  ETL Pipeline    │──▶│  Processed      │  │
│  │   (3 Cities)   │    │  (src/data/)     │   │  Parquet + JSON │  │
│  └────────────────┘    └──────────────────┘   └─────────────────┘  │
│                                                          │           │
│                                                          ▼           │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │              PyTorch DataLoader (Padded Batches)              │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                │                                     │
│                                ▼                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                 DUAL-STREAM PRIVILEGED TEACHER               │   │
│  │  ┌───────────────────┐           ┌───────────────────┐      │   │
│  │  │  Teacher Geo      │           │  Teacher Kin      │      │   │
│  │  │  Encoder          │           │  Encoder          │      │   │
│  │  │  (BiMamba + ℓ2)   │           │  (BiMamba + ℓ2)   │      │   │
│  │  └───────────────────┘           └───────────────────┘      │   │
│  │          │                                 │                 │   │
│  │          └─────────────┬───────────────────┘                 │   │
│  │                        ▼                                     │   │
│  │              h_T = [h_T^geo || h_T^kin]                      │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                │                                     │
│                                ▼                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │          QUERY STUDENT (Inference-Only Inputs)              │   │
│  │  ┌───────────────────┐           ┌───────────────────┐      │   │
│  │  │  Student Geo      │           │  Student Kin      │      │   │
│  │  │  Encoder          │           │  Encoder          │      │   │
│  │  │  (BiMamba + ℓ2)   │           │  (BiMamba + ℓ2)   │      │   │
│  │  └───────────────────┘           └───────────────────┘      │   │
│  │          │                                 │                 │   │
│  │          └─────────────┬───────────────────┘                 │   │
│  │                        ▼                                     │   │
│  │              h_Q = [h_Q^geo || h_Q^kin]                      │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                │                                     │
│                    ┌───────────┴───────────┐                        │
│                    ▼                       ▼                        │
│  ┌────────────────────────────┐   ┌────────────────────────────┐   │
│  │  Stage 1 Loss:             │   │  Stage 2 Decoder:          │   │
│  │  - InfoNCE Contrastive     │   │  - ST Trip Generator       │   │
│  │  - Cosine Distance         │   │  - Internal Clock Head     │   │
│  │  (Train Teacher, Student)  │   │  - Soft Nested Prism       │   │
│  └────────────────────────────┘   │  (Frozen Student → Gen)    │   │
│                                    └────────────────────────────┘   │
│                                                   │                  │
│                                                   ▼                  │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                     OUTPUTS & METRICS                        │   │
│  │  - Predicted Route: [l_1, ..., l_N]                          │   │
│  │  - Predicted Times: [t_1, ..., t_N]                          │   │
│  │  - Inner-F1, Inner-Pairs-F1, Cat-Inner-F1, REP              │   │
│  │  - PVR-Kin, PVR-Act, PVR-Strict, Time-MAE, Log-Detour-MAE  │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 2. Module Responsibilities

### 2.1 Data Pipeline (src/data/)

#### category_map.py
**Purpose:** Deterministic 10-macro-category mapper for Foursquare venues  
**Input:** Raw venue_category_name string  
**Output:** Integer category ID ∈ {0=UNK, 1=Food, 2=Cafe, 3=Nightlife, 4=Arts, 5=Outdoors, 6=Shop, 7=Transport, 8=Professional, 9=Entertainment}  
**Mode:** Category-free mode for gowalla_ca (all cat_id=0, has_categories=False)

#### etl.py
**Purpose:** Raw parsing → clean user-disjoint Parquet splits  
**Steps:**
1. Coordinate sanity checks
2. Sort by (user_id ASC, ts_utc ASC)
3. Consecutive duplicate collapse (same POI within 6h → keep earliest)
4. Session segmentation (gap > 6h starts new trajectory)
5. GPS teleport removal (split at hops > 120 km/h)
6. Trip duration & length filter (L ≥ 5, B ∈ [1800s, 64800s])
7. No-stitch k-core POI filtering (drop entire trajectory if any POI outside vocab)
8. Strict user-disjoint splits (70% train, 10% val, 20% test users)

**Output:** {train,val,test}.parquet, poi_table.parquet, etl_report.json

#### calibration.py
**Purpose:** Train-only kinematic quantile estimation  
**Input:** train.parquet  
**Output:** calibration.json containing:
- v_walk_kmh: 5.0 (universal pedestrian floor)
- v_p50_kmh: 50th percentile train hop speed
- v_ref_kmh: 75th percentile train hop speed
- v_cap_kmh: 95th percentile train hop speed (clipped [15.0, 80.0])
- tau_hop_p10_sec: 10th percentile train Δt_i
- tau_cat_p25_sec[c]: 25th percentile per-category train Δt_i
- d_max_km: 99th percentile pairwise POI distance

**Zero Test Leakage:** All constants computed STRICTLY from train split

#### dataset.py
**Purpose:** PyTorch Dataset with explicit padding masks  
**Output Batch Tensors:**
- poi_ids: [B, L] int64
- cat_ids: [B, L] int64
- lats, lons: [B, L] float32
- ts_utc: [B, L] int64
- dt_sec: [B, L-1] float32 (privileged)
- hop_dist_km: [B, L-1] float32 (privileged)
- mask: [B, L] bool (1=real, 0=pad)
- query_dict: {l_s, t_s, l_e, t_e, N, B, od_dist_km, eta}

---

### 2.2 Model Components (src/models/)

#### backbone.py
**BiMambaWrapper:**
- Primary: mamba_ssm (CUDA)
- Fallback: nn.LSTM (CPU testing)
- Input: [B, L, D_emb]
- Output: [B, L, D_hidden]

#### embeddings.py
**CheckInEmbedding (Shared Across All Modules):**
- POI embedding: [vocab_size, D_poi]
- Category embedding: [10, D_cat] (or zero if has_categories=False)
- Cyclic time: sin/cos(2π * hour/24) + sin/cos(2π * dow/7)
- OD distances: normalized Haversine to l_s and l_e
- Output: [B, L, D_emb] where D_emb = D_poi + D_cat + 4 (time) + 2 (OD)

#### ekd_baseline.py
**EKD-Trip (vanilla):**
- Trajectory Teacher: BiMamba on full sequence → h_T
- Query Student: MLP on (l_s, l_e, N, B) → h_Q
- Stage 1 Loss: MSE(h_Q, h_T)
- Stage 2 Decoder: Autoregressive LSTM + attention

**EKD-Trip + Cat:**
- Add category embeddings to CheckInEmbedding
- Otherwise identical to vanilla EKD-Trip

**EKD-Trip + Static Ellipse:**
- EKD-Trip + Cat inference
- Post-hoc mask: reject candidate POI l if distance violates static Hägerstrand ellipse
- Fallback to next-best candidate if top-1 rejected

#### stp_pkd.py
**STP-PKD (Full Model):**

**Dual-Stream Privileged Teacher:**
- Teacher Geo: BiMamba on CheckInEmbedding(poi, cat, time, OD) → h_T^geo, ℓ2-normalize
- Teacher Kin: BiMamba on CheckInEmbedding + dt_sec + hop_dist_km → h_T^kin, ℓ2-normalize
- Concat: h_T = [h_T^geo || h_T^kin] ∈ [B, 2*D_hidden]

**Query Student (Inference-Only Inputs):**
- Student Geo: BiMamba on QueryEmbedding(l_s, l_e, N, B, time_context) → h_Q^geo, ℓ2-normalize
- Student Kin: BiMamba on QueryEmbedding + v_min(Q), eta(Q) → h_Q^kin, ℓ2-normalize
- Concat: h_Q = [h_Q^geo || h_Q^kin] ∈ [B, 2*D_hidden]

**Stage 1 Loss (Manifold-Preserving Distillation):**
- InfoNCE contrastive: in-batch negatives, temperature τ=0.07
- Cosine distance: 1 - cos(h_T, h_Q)
- Combined: L_stage1 = L_infonce + λ_cos * L_cosine

**Stage 2 ST Trip Generator (Frozen Student → Decoder):**
- Input: Frozen h_Q
- Autoregressive decoder with attention over h_Q
- Internal Clock Head: log-normal inter-checkin time prediction
- Soft Nested Prism Potential: differentiable energy term
  - Zero-initialized weight: α_prism = 0.0 at epoch 0
  - Prism deficit: δ_i = max(0, cumulative_travel + category_dwell - remaining_budget)
  - Energy: E_prism = α_prism * sum(δ_i^2)
- Combined logits: logit_final = logit_base - E_prism

**Learned Category Dwell Floors:**
- Per-category minimum dwell: τ̄_c ∈ [0, 3600s], learned via backprop
- gowalla_ca mode: collapse to single global τ̄_global

---

### 2.3 Metrics (src/metrics/)

#### route_metrics.py
**Inner-F1 (Multiset-Safe):**
```python
def inner_f1(pred, gold):
    A = gold[1:-1]
    A_hat = pred[1:-1]
    C_A = Counter(A)
    C_A_hat = Counter(A_hat)
    tp = sum(min(C_A[x], C_A_hat[x]) for x in set(A) | set(A_hat))
    return tp / len(A)
```

**Inner-Pairs-F1 (Strict Ordering):**
```python
def inner_pairs_f1(pred, gold):
    A = gold[1:-1]
    A_hat = pred[1:-1]
    P_A = Counter((A[a], A[b]) for a in range(len(A)) for b in range(a+1, len(A)) if A[a] != A[b])
    P_A_hat = Counter((A_hat[a], A_hat[b]) for a in range(len(A_hat)) for b in range(a+1, len(A_hat)) if A_hat[a] != A_hat[b])
    tp_pairs = sum(min(P_A[p], P_A_hat[p]) for p in set(P_A) | set(P_A_hat))
    return tp_pairs / comb(len(A), 2) if len(A) >= 2 else 0.0
```

**Cat-Inner-F1:** Apply inner_f1 to category sequences [c(l) for l in seq[1:-1]]

**REP (Repetition Ratio):**
```python
def rep(pred):
    return 1.0 - len(set(pred)) / len(pred)
```

#### kinematic_metrics.py
**PVR-Kinematic:**
```python
def pvr_kin(pred_route, query, calib):
    D_hat = sum(haversine(pred_route[i], pred_route[i+1]) for i in range(len(pred_route)-1))
    travel_time = D_hat / calib['v_ref_kmh'] * 3600  # seconds
    overhead = (len(pred_route) - 2) * calib['tau_hop_p10_sec']
    return int(travel_time + overhead > query['budget_sec'])
```

**PVR-Activity (when has_categories=True):**
```python
def pvr_act(pred_route, pred_cats, query, calib):
    D_hat = sum(haversine(pred_route[i], pred_route[i+1]) for i in range(len(pred_route)-1))
    travel_time = D_hat / calib['v_ref_kmh'] * 3600
    dwell_time = sum(calib['tau_cat_p25_sec'][pred_cats[i]] for i in range(1, len(pred_route)-1))
    return int(travel_time + dwell_time > query['budget_sec'])
```

**Time-MAE (Minutes):**
```python
def time_mae(pred_times, gold_times):
    # pred_times from internal clock head (STP-PKD) or constant-velocity interpolation (baselines)
    inner_pred = pred_times[1:-1]
    inner_gold = gold_times[1:-1]
    return np.mean(np.abs(np.array(inner_pred) - np.array(inner_gold))) / 60.0
```

#### stats.py
**Paired Bootstrap (B=10,000):**
```python
def paired_bootstrap_test(model_scores, baseline_scores, n_bootstrap=10000, seed=2026):
    deltas = model_scores - baseline_scores
    rng = np.random.default_rng(seed)
    boot_means = [np.mean(rng.choice(deltas, size=len(deltas), replace=True)) 
                  for _ in range(n_bootstrap)]
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    p_value = 2 * min(np.mean(boot_means >= 0), np.mean(boot_means <= 0))
    return ci_low, ci_high, p_value
```

---

## 3. Training Pipeline (src/train.py)

### Two-Stage Training Protocol

**Stage 1: Distillation (Epochs 1-50)**
- Train: Teacher (all params) + Student (all params)
- Loss: L_infonce + λ_cos * L_cosine
- Optimizer: AdamW (lr=1e-4, weight_decay=1e-5)
- Scheduler: CosineAnnealingLR
- Save best checkpoint by validation InfoNCE loss

**Stage 2: Generation (Epochs 51-100)**
- Freeze: Student (all params)
- Train: ST Trip Generator (decoder + internal clock + prism weight α_prism)
- Initial α_prism: 0.0 (zero-init parity contract)
- Loss: CrossEntropyLoss (route) + MSE (time) + L_prism
- Optimizer: AdamW (lr=1e-4)
- Save best checkpoint by validation Inner-F1

### Checkpoint Resume & Drive Backup
- Save every 5 epochs to Google Drive: `{run_id}/checkpoint_epoch{n}.pt`
- Resume: Load latest checkpoint, restore optimizer state, continue from epoch n+1
- Deterministic seeding: torch.manual_seed(seed), np.random.seed(seed)

---

## 4. Manifest & Artifact Contract

### manifest.json Schema (Immutable)
```json
{
  "run_id": "p2_fsq_nyc_stp_pkd_s42_20261220_143012",
  "phase": "phase2_main",
  "git_sha": "a1b2c3d4...",
  "is_dirty": false,
  "config_path": "configs/stp_pkd_fsq_nyc.yaml",
  "config_sha256": "...",
  "city": "fsq_nyc",
  "dataset_sha256": "...",
  "model": "stp_pkd",
  "seed": 42,
  "metrics": {
    "overall": {"inner_f1": 0.0, "pvr_kin": 0.0, "time_mae_min": 0.0, ...},
    "strata": {"loose": {...}, "moderate": {...}, "tight": {...}}
  },
  "predictions_path": "runs/.../test_predictions.parquet"
}
```

### test_predictions.parquet Schema
```
trip_id | pred_poi_ids | pred_times | gold_poi_ids | gold_times | inner_f1 | pvr_kin | time_mae | ...
```

---

## 5. Test Contract (tests/test_invariants.py)

All 8 mandatory invariant tests MUST pass before any training run is valid:
1. **test_metrics_endpoint_exclusion:** Verify Inner-F1 uses seq[1:-1] only
2. **test_metrics_multiset_safety:** Verify duplicate-POI exploit blocked
3. **test_student_no_leak:** Assert Student forward receives NO intermediate POIs/times
4. **test_zero_init_prism_parity:** At epoch 0 Stage 2, logits match frozen Stage 1 within 1e-5
5. **test_pvr_calibration_sanity:** Ground-truth PVR-Strict < 5%, PVR-Kin ≤ 15%
6. **test_user_disjoint_splits:** Assert train_users ∩ test_users = ∅
7. **test_dirty_manifest_rejection:** Assert pipeline rejects is_dirty=true runs
8. **test_gowalla_category_free_mode:** Assert gowalla_ca has cat_id=0, τ̄_c → τ̄_global

---

## 6. Data Flow Diagram

```
Raw Dataset (txt/csv)
    ↓
etl.py → {train,val,test}.parquet + poi_table.parquet + etl_report.json
    ↓
calibration.py (train only) → calibration.json
    ↓
dataset.py → PyTorch DataLoader [B, L, features] + explicit masks
    ↓
┌───────────────────────────────────────┐
│          Training Loop                │
│  Stage 1: Teacher + Student           │
│  Stage 2: Frozen Student → Generator  │
└───────────────────────────────────────┘
    ↓
Checkpoint: best.pt (Drive backup)
    ↓
Inference: test.parquet → predictions
    ↓
Metrics Evaluation: src/metrics/
    ↓
manifest.json + test_predictions.parquet → runs/<run_id>/
    ↓
Ledger: docs/04_LEDGER_AND_PAPER_BLUEPRINT.md
    ↓
Automated Tables/Figures: scripts/build_latex_tables.py
```

---

## 7. Key Design Decisions & Rationale

### Why Manifold-Preserving Distillation (InfoNCE + Cosine)?
**Problem:** Euclidean MSE causes centroid collapse when Teacher and Student embeddings live on hyperspheres.  
**Solution:** InfoNCE contrastive + cosine distance preserves angular separation and in-batch negative mining.

### Why Zero-Init Prism Weight?
**Problem:** Non-zero initial α_prism would alter Stage 2 epoch-0 logits vs. frozen Stage 1 generator.  
**Solution:** Initialize α_prism=0.0 so Stage 2 starts at exact parity, then backprop learns optimal prism strength.

### Why No-Stitch k-Core?
**Problem:** Dropping a single middle POI and stitching neighbors fabricates impossible travel speeds and destroys true Δt_i.  
**Solution:** Drop entire trajectory if any POI outside vocab; keeps kinematic traces physically valid.

### Why Continuous Kinematic Path Descriptors?
**Problem:** Legacy 4-class discrete travel modes (walk/bike/car/transit) have length-degenerate support and don't generalize to gowalla_ca suburban driving regimes.  
**Solution:** Continuous velocity distributions + learned category dwell floors adapt to city-specific mobility patterns.

### Why Category-Free Mode for Gowalla?
**Purpose:** Test whether kinematic PKD still wins when semantic category labels are absent (generalizes to POI datasets lacking venue taxonomy).

---

## 8. File Organization

```
stp-pkd-trip/
├── .kiro/
│   └── specs/stp-pkd/
│       ├── requirements.md
│       ├── design.md (this file)
│       └── tasks.md
├── configs/
│   ├── stp_pkd_fsq_nyc.yaml
│   ├── stp_pkd_fsq_tky.yaml
│   └── stp_pkd_gowalla_ca.yaml
├── data/
│   ├── raw/                        # gitignored
│   └── processed/<city>/
│       ├── train.parquet
│       ├── val.parquet
│       ├── test.parquet
│       ├── poi_table.parquet
│       ├── calibration.json
│       └── etl_report.json
├── docs/
│   ├── 01_RESEARCH_PRD.md
│   ├── 02_DATA_AND_METRICS_SPEC.md
│   ├── 03_TRD_STP_PKD.md
│   └── 04_LEDGER_AND_PAPER_BLUEPRINT.md
├── paper/
│   ├── main.tex
│   ├── tables/                     # auto-generated
│   └── figures/                    # auto-generated
├── runs/
│   └── <run_id>/
│       ├── manifest.json
│       ├── test_predictions.parquet
│       └── checkpoints/
├── scripts/
│   ├── phase0_kinematic_gate.py
│   ├── train_baselines.py
│   ├── train_stp_pkd.py
│   ├── build_latex_tables.py
│   └── build_figures.py
├── src/
│   ├── data/
│   │   ├── category_map.py
│   │   ├── etl.py
│   │   ├── calibration.py
│   │   └── dataset.py
│   ├── metrics/
│   │   ├── route_metrics.py
│   │   ├── kinematic_metrics.py
│   │   └── stats.py
│   ├── models/
│   │   ├── backbone.py
│   │   ├── embeddings.py
│   │   ├── ekd_baseline.py
│   │   ├── baselines_other.py
│   │   └── stp_pkd.py
│   └── train.py
├── tests/
│   └── test_invariants.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements_colab.txt
├── AGENTS.md
└── README.md
```
