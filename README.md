# STP-PKD: Space-Time Prism Privileged Knowledge Distillation for Physically Feasible Trip Recommendation

**Status:** Phase 0 (Pre-Implementation Spec Lock)  
**Owner:** Arun Kumar Mishra  
**Target Venues:** ACM SIGSPATIAL 2027, ACM CIKM 2027, TMLR (fallback)

---

## Project Overview

Multi-stop trip queries $Q = (l_s, t_s, l_e, t_e, N)$ impose cascading, dynamically shrinking space-time constraints that depend on unobserved intermediate travel and dwell times. By distilling privileged kinematic pacing trajectories $(\Delta t_1, \dots, \Delta t_{N-1})$ alongside spatial transitions into a query encoder and decoding via a differentiable Soft Nested Space-Time Prism potential, **STP-PKD** improves both intermediate-POI accuracy and physical time-budget feasibility.

---

## Repository Structure

```
stp-pkd-trip/
├── .kiro/
│   └── specs/stp-pkd/        # Kiro spec files (requirements, design, tasks)
├── configs/                   # YAML config files for training runs
├── data/
│   ├── raw/                   # Downloaded datasets (gitignored)
│   └── processed/             # Parquet splits + calibration.json (gitignored)
├── docs/                      # Research specs (PRD, Data Spec, TRD, Ledger)
├── paper/                     # LaTeX manuscript + auto-generated tables/figures
├── runs/                      # Training run manifests + predictions (gitignored)
├── scripts/                   # ETL, training, table/figure builders
├── src/
│   ├── data/                  # ETL pipeline, calibration, PyTorch Dataset
│   ├── metrics/               # Route accuracy, kinematic feasibility, stats
│   ├── models/                # Backbones, embeddings, baselines, STP-PKD
│   └── train.py               # CLI entrypoint with manifest writer
├── tests/                     # Mandatory invariant tests (8 tests)
├── .gitignore
├── AGENTS.md                  # Scientific constitution (binding rules)
├── pyproject.toml
├── requirements.txt           # CPU-safe dependencies (local dev)
├── requirements_colab.txt     # CUDA dependencies (Colab GPU)
└── README.md                  # This file
```

---

## Setup & Installation

### 1. Clone Repository
```bash
git clone <repository-url>
cd stp-pkd-trip
```

### 2. Install Dependencies (Local Dev)
```bash
pip install -r requirements.txt
```

### 3. Install Dependencies (Colab GPU)
```bash
pip install -r requirements_colab.txt
```

### 4. Download Datasets

Download raw datasets into `data/raw/` (this directory is gitignored):

#### Foursquare-NYC & Foursquare-TKY (Yang et al., 2015)
- **Source:** [Dingqi Yang's Site](https://sites.google.com/site/yangdingqi/home/foursquare-dataset) or [Kaggle](https://www.kaggle.com/chetanism/foursquare-nyc-and-tokyo-checkin-dataset)
- **Files:** Download `dataset_tsmc2014.zip`, extract:
  - `dataset_TSMC2014_NYC.txt` → `data/raw/`
  - `dataset_TSMC2014_TKY.txt` → `data/raw/`

#### Gowalla (SNAP)
- **Source:** [Stanford SNAP](https://snap.stanford.edu/data/loc-gowalla.html)
- **File:** Download `loc-gowalla_totalCheckins.txt.gz`, extract:
  - `loc-gowalla_totalCheckins.txt` → `data/raw/`

---

## Running Tests

All 8 mandatory invariant tests MUST pass before any training run is valid:

```bash
pytest tests/test_invariants.py -v
```

**Expected Output:**
```
8 passed, 1 skipped (real data validation skipped until ETL runs)
```

---

## Phase 0: Data ETL & Gate 0 (Days 1-3)

### Step 1: Run ETL Pipeline
```bash
# To be implemented by Antigravity in src/data/etl.py
python scripts/run_etl.py --city fsq_nyc
python scripts/run_etl.py --city fsq_tky
python scripts/run_etl.py --city gowalla_ca
```

**Output:**
- `data/processed/<city>/train.parquet`
- `data/processed/<city>/val.parquet`
- `data/processed/<city>/test.parquet`
- `data/processed/<city>/poi_table.parquet`
- `data/processed/<city>/calibration.json`
- `data/processed/<city>/etl_report.json`

### Step 2: Run Gate 0 Kinematic Feasibility Audit
```bash
python scripts/phase0_kinematic_gate.py
```

**Gate 0 Pass Criteria (ALL 3 MUST PASS):**
1. **Category Dwell Signal:** Kruskal-Wallis H-test p < 0.001 AND max/min ratio ≥ 1.5× in ≥2 cities
2. **Baseline Prism Violations:** EKD-Trip + Cat exhibits PVR ≥ 15% on Tight-Budget queries OR Inner-F1 degradation Δ ≥ 0.05 (p < 0.01)
3. **Learnable Catalog Density:** Each city yields n_test ≥ 500 AND EKD-Trip + Cat Inner-F1 ≥ 0.15

**If Gate 0 fails:** STOP and diagnose root cause before implementing STP-PKD (see contingency plans in `docs/01_RESEARCH_PRD.md`).

---

## Phase 1: Baseline Suite (Weeks 1-2)

### Train All Baselines (5 Seeds × 3 Cities)
```bash
# EKD-Trip baselines
python -m src.train --config configs/ekd_vanilla_fsq_nyc.yaml --seed 42
python -m src.train --config configs/ekd_cat_fsq_nyc.yaml --seed 42
python -m src.train --config configs/ekd_static_ellipse_fsq_nyc.yaml --seed 42

# Other baselines (MatTrip, DeepTrip, AR-Trip, Bert-Trip, heuristics)
python scripts/train_baselines.py --city fsq_nyc --seeds 42,123,777,1024,2026
```

**Output:** `runs/<run_id>/manifest.json` + `runs/<run_id>/test_predictions.parquet`

---

## Phase 2: STP-PKD Implementation (Weeks 3-4)

### Train STP-PKD (5 Seeds × 3 Cities)
```bash
python -m src.train --config configs/stp_pkd_fsq_nyc.yaml --seed 42
python -m src.train --config configs/stp_pkd_fsq_tky.yaml --seed 42
python -m src.train --config configs/stp_pkd_gowalla_ca.yaml --seed 42
```

**Gate 2 Pass Criteria (Primary Publishability Bar):**
- PVR reduction ≥ 30% on Tight-Budget queries vs. EKD-Trip + Cat (paired bootstrap p < 0.05)
- Statistically significant reduction vs. EKD-Trip + Static Ellipse (p < 0.05)
- Time-MAE reduction significant vs. constant-velocity interpolation (p < 0.05)
- Inner-F1 and Inner-Pairs-F1 match or improve vs. EKD-Trip + Cat

---

## Phase 3: Ablations & Sensitivity (Week 5)

```bash
python scripts/train_ablations.py --city fsq_nyc --seeds 42,123,777,1024,2026
```

**Ablation Variants:**
1. w/o Kinematic Teacher
2. w/o Soft Nested Prism
3. w/o Category Dwell Floors
4. MSE instead of InfoNCE
5. 4-Class TMPH instead of Continuous KinAux

---

## Phase 4: Automated Artifacts & Manuscript (Weeks 6-7)

### Generate LaTeX Tables
```bash
python scripts/build_latex_tables.py --output paper/tables/
```

**Output:**
- `paper/tables/table2_main_results.tex`
- `paper/tables/table3_static_ellipse.tex`
- `paper/tables/table4_ablations.tex`

### Generate Figures
```bash
python scripts/build_figures.py --output paper/figures/
```

**Output:**
- `paper/figures/fig1_tightness_pvr.pdf`
- `paper/figures/fig2_tightness_inner_f1.pdf`
- `paper/figures/fig3_ablation_bars.pdf`
- `paper/figures/fig4_time_mae_violin.pdf`
- `paper/figures/fig5_7_case_studies.pdf`

### Compile Manuscript
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## Key Metrics

### Axis A: Intermediate-POI Accuracy (seq[1:-1] only)
- **Inner-F1:** Multiset-safe F1 (immune to duplicate-POI exploitation)
- **Inner-Pairs-F1:** Strict relative ordering among inner POIs
- **Cat-Inner-F1:** Semantic coherence (when has_categories=True)
- **REP:** Repetition ratio (↓ better)

### Axis B: Physical & Kinematic Feasibility
- **PVR-Kinematic:** Primary prism violation rate (v_ref + τ_hop,p10)
- **PVR-Activity:** Category-dwell prism violation (when has_categories=True)
- **PVR-Strict:** Pure teleportation lower bound (v_cap)
- **Time-MAE:** Intermediate arrival-time error (minutes, ↓ better)
- **Log-Detour-MAE:** Spatial geometry fidelity (↓ better)

---

## Scientific Guardrails (Binding)

Read `AGENTS.md` before proposing code or running scripts. Key rules:
1. **No Endpoint-Inflated Metrics:** Primary claims use Inner-F1 (seq[1:-1]) only
2. **Zero Information Leakage:** Student may ONLY receive query inputs $(l_s, t_s, l_e, t_e, N)$
3. **Zero-Init Prism Parity:** α_prism = 0.0 at epoch 0 of Stage 2
4. **Test-First Gate:** No training run is valid unless `pytest tests/test_invariants.py` passes
5. **Immutable Manifests:** Runs with `is_dirty=true` are barred from paper tables
6. **Hard Phase Gates:** Do NOT implement STP-PKD (Phase 2) until Gate 0 passes

---

## Citation

```bibtex
@inproceedings{mishra2027stppkd,
  title={Space-Time Prism Privileged Knowledge Distillation for Physically Feasible Trip Recommendation},
  author={Mishra, Arun Kumar},
  booktitle={Proceedings of ACM SIGSPATIAL 2027},
  year={2027}
}
```

---

## License

MIT License (see LICENSE file)

---

## Contact

For questions or collaboration inquiries, contact: am4aryanmishra@gmail.com

---

**Next Steps:**
1. ✅ Spec files locked in `.kiro/specs/stp-pkd/`
2. ✅ Test suite locked in `tests/test_invariants.py` (8/8 passing)
3. ✅ Dependencies locked in `pyproject.toml` and `requirements.txt`
4. ⏳ Antigravity implements `src/data/etl.py` and runs Gate 0 audit
5. ⏳ Baselines training (Phase 1)
6. ⏳ STP-PKD implementation (Phase 2, after Gate 0 pass)
