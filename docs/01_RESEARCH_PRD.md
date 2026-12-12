# 01_RESEARCH_PRD.md — Research Product Requirements Document (`STP-PKD`)

**Project:** `STP-PKD` — *Space-Time Prism Privileged Knowledge Distillation for Physically Feasible Trip Recommendation*  
**Owner:** Arun Kumar Mishra  
**Status:** Active — Phase 0 (Pre-Implementation Spec Lock)  
**Target Venues:**
1. **Primary:** ACM SIGSPATIAL 2027 (Research Track — expected window late May / early June 2027, 10 pages excl. refs)
2. **Primary (Double-Blind):** ACM CIKM 2027 (Sydney, Oct 25–29, 2027 — predicted deadline ~May 23, 2027, 9–10 pages)
3. **Fast-Track Journal Fallback:** TMLR (*Transactions on Machine Learning Research*, rolling submission March–April 2027)

---

## 1. Executive Thesis & Scientific Gap

### The Unsolved Problem
Query-based trip recommendation takes a spatio-temporal user query $Q = (l_s, t_s, l_e, t_e, N)$ and generates an ordered itinerary $tr = \langle l_1, l_2, \dots, l_N \rangle$ with $l_1 = l_s$ and $l_N = l_e$. State-of-the-art neural methods—including Privileged Knowledge Distillation frameworks such as `EKD-Trip` (AAAI 2026)—successfully distill historical spatial transitions into a query encoder, yet **discard the intermediate check-in timestamps $(t_2, \dots, t_{N-1})$ during decoding**. Because their decoders lack an internal clock and model only spatial proximity and remaining POI count $(N - i)$, generated itineraries frequently violate the query's physical time budget $B = t_e - t_s$, recommending physically unreachable detours or ignoring venue-category dwell times (e.g., museum vs. transit stop).

### Why Classical GIS Space-Time Prisms Are Not Enough
Hägerstrand's classical Space-Time Prism defines a single static reachability ellipse between $(l_s, t_s)$ and $(l_e, t_e)$. In multi-stop trip generation ($N \ge 5$), however, feasible space is **not** a static ellipse—it is a **cascading sequence of nested, dynamically shrinking prisms**. Reachability at step $i$ depends on the remaining budget $B_i = t_e - t_{i-1}$, which is governed by unobserved cumulative travel and dwell times across steps $1 \dots i-1$.

### Core Innovation (`STP-PKD`)
We exploit the realized kinematic pacing trace $\Delta \mathbf{t} = \langle \Delta t_1, \dots, \Delta t_{N-1} \rangle$ (where $\Delta t_i = t_{i+1} - t_i$) as a **novel source of training-time Privileged Information**:
1. **Dual-Stream Privileged Teacher:** Encodes both spatial-semantic transitions ($h_T^{\text{geo}}$) and privileged kinematic pacing dynamics ($h_T^{\text{kin}}$) onto unit hyperspheres.
2. **Manifold-Preserving Student Distillation:** Aligns the query-only Student $(h_Q^{\text{geo}}, h_Q^{\text{kin}})$ via InfoNCE contrastive + cosine loss (preventing Euclidean MSE centroid collapse) plus **Continuous Kinematic Path Descriptors** (replacing length-degenerate 4-class discrete travel modes).
3. **Joint Internal Clock + Differentiable Soft Nested Prism Potential:** Equips the Trip Generator with a log-normal inter-check-in time head and a zero-initialized differentiable prism energy term incorporating learned per-category minimum dwell floors $\bar{\tau}_c$.

---

## 2. Research Questions (Mapped Directly to Paper Tables & Figures)

| RQ | Research Question | Primary Metric(s) | Target Proof Artifact |
| :--- | :--- | :--- | :--- |
| **RQ1** | **Joint Quality & Physical Feasibility:** Does `STP-PKD` reduce time-budget violations and arrival-time error while improving intermediate-POI accuracy over SOTA sequence and PKD baselines? | `Inner-F1`, `Inner-Pairs-F1`, `Cat-Inner-F1`, `PVR`, `Time-MAE`, `REP` | **Table 2** (Main 5-seed results across 3 cities) |
| **RQ2** | **Budget-Tightness Scaling:** Do pure sequence recommenders degrade sharply as query time budgets tighten ($\eta(Q) \uparrow$), and does `STP-PKD` maintain physical feasibility and accuracy under tight constraints? | `PVR` and `Inner-F1` stratified by $\eta(Q)$ quartiles (Loose / Moderate / Tight) | **Figure 1 & Figure 4** (Tightness stratification curves) |
| **RQ3** | **Cascading Kinematic PKD vs. Static Masking:** Does distilling privileged kinematic pacing + learned category dwell floors significantly outperform post-hoc static ellipse filtering? | `STP-PKD` vs. `EKD-Trip + Static Ellipse` on `PVR`, `Time-MAE`, `Inner-F1` | **Table 2 & Table 3** (Direct comparison + spatial case study) |
| **RQ4** | **Component Attribution:** What is the exact marginal effect of each design pillar (Kinematic Teacher Stream, Soft Nested Prism Potential, Category Dwell Floors, InfoNCE vs. MSE, Continuous Aux vs. 4-class TMPH)? | Delta on `Inner-F1`, `Inner-Pairs-F1`, `PVR`, `Time-MAE` | **Table 4** (5-variant surgical ablation + hyperparameter sensitivity) |

---

## 3. Target Datasets & Baseline Suite

### Benchmark Datasets (Strict $L \ge 5$, User-Disjoint, $k$-Core Filtered)
1. **Foursquare-NYC** (Yang et al., 2015): 227,428 raw check-ins (Apr 2012–Feb 2013) with GPS, timestamps, and fine-grained venue categories.
2. **Foursquare-TKY** (Yang et al., 2015): 573,703 raw check-ins (Apr 2012–Feb 2013) with GPS, timestamps, and fine-grained venue categories.
3. **Gowalla-CA** (Cho et al., 2011 / Yuan et al., 2013): California/Nevada check-ins (Feb 2009–Oct 2010) testing suburban/driving urban speed regimes alongside NYC/Tokyo transit-pedestrian regimes.

*(Note: Legacy 27–30 POI Flickr datasets are excluded from main claims due to $L=3$ degeneracy and insufficient test power.)*

### Required Baseline Suite (All Evaluated Under Identical Splits & Metrics)
- **Heuristics / Classical:** `Most-Frequent-Inner`, `Category-Popularity`, `First-Order Markov`
- **Supervised & Self-Supervised Neural:** `MatTrip` (Bi-LSTM + attention), `DeepTrip`, `AR-Trip`, `Bert-Trip`
- **Direct PKD Baselines:**
  - `EKD-Trip` (vanilla, matching AAAI 2026)
  - `EKD-Trip + Cat` (apples-to-apples baseline adding identical POI category embeddings)
  - `EKD-Trip + Static Ellipse` (mandatory Reviewer-2 baseline: `EKD-Trip + Cat` constrained at inference by a classical static Hägerstrand ellipse mask)

---

## 4. Phased Execution Plan & Hard Go/No-Go Gates

Agents MUST NOT advance to the next phase until the current gate passes and its verification JSON is logged in `docs/04_LEDGER_AND_PAPER_BLUEPRINT.md`.

### Phase 0: Data ETL & 48-Hour Kinematic Feasibility Gate (Days 1–3)
- **Deliverables:** `src/data/` ETL pipeline, `src/metrics/` verified by `pytest tests/test_invariants.py`, and `scripts/phase0_kinematic_gate.py`.
- **GATE 0 (ALL 3 MUST PASS BEFORE IMPLEMENTING `STP-PKD`):**
  1. **Real Category Dwell Signal:** Kruskal-Wallis H-test of inter-check-in intervals $\Delta t_i$ across top-15 POI categories achieves $p < 0.001$ AND $\ge 1.5\times$ ratio between highest-median and lowest-median category durations in at least 2 of 3 cities.
     - *Contingency if failed:* Drop learnable category dwell floors $\bar{\tau}_c$ from the deficit formula; rely strictly on distance-velocity prisms + global hop floor $\tau_{\text{hop}}$.
  2. **Real Baseline Prism Violations:** Clean 3-seed `EKD-Trip + Cat` on $L \ge 5$ exhibits `PVR` $\ge 15\%$ on Tight-Budget queries (top quartile of $\eta(Q)$) OR a statistically significant Inner-F1 degradation ($\Delta \ge 0.05$, $p < 0.01$) between Loose and Tight budget quartiles.
     - *Contingency if failed:* Audit speed calibration $v_{\text{cap}}$ and session gap cutoffs (e.g., 6h vs. 8h trip segmentation). If baseline `PVR` remains $< 5\%$ under realistic urban speeds, STOP and redesign before building `STP-PKD`.
  3. **Learnable Catalog Density & Statistical Power:** After $k$-core filtering ($k \in \{10, 15, 20\}$), each city yields $n_{\text{test}} \ge 500$ user-disjoint trips with $L \ge 5$, and `EKD-Trip + Cat` achieves `Inner-F1` $\ge 0.15$ (confirming non-degenerate signal above random).
     - *Contingency if failed:* Tune $k$-core threshold $k$ (keeping catalog in 400–2,000 active POIs) so Inner-F1 sits in a high-signal dynamic range; freeze the selected $k$ permanently before Phase 1.

### Phase 1: Full Baseline Suite (Weeks 1–2)
- **Deliverables:** 5-seed runs (`42, 123, 777, 1024, 2026`) for all 10 baselines across NYC, TKY, and Gowalla-CA on Colab T4/L4 GPU with Drive checkpointing and immutable `manifest.json` outputs.
- **GATE 1:** Zero `is_dirty: true` runs; every baseline passes `test_invariants.py`; `EKD-Trip + Cat` and `EKD-Trip + Static Ellipse` baselines locked in ledger.

### Phase 2: `STP-PKD` Implementation & Main Runs (Weeks 3–4)
- **Deliverables:** `src/models/stp_pkd.py` matching `docs/03_TRD_STP_PKD.md`, passing `test_student_no_leak()` and `test_zero_init_prism_parity()`, trained across all 5 seeds on all 3 cities.
- **GATE 2 (Primary Publishability Bar):**
  - Relative `PVR` reduction $\ge 30\%$ on Tight-Budget queries vs. `EKD-Trip + Cat` AND statistically significant reduction vs. `EKD-Trip + Static Ellipse` (paired bootstrap $p < 0.05$).
  - Significant `Time-MAE` reduction vs. constant-velocity baseline interpolation ($p < 0.05$).
  - Strictly matches or improves `Inner-F1` and `Inner-Pairs-F1` over `EKD-Trip + Cat` (no "feasibility at the cost of dumb/short-hop accuracy" trade-off).

### Phase 3: Surgical Ablations, Sensitivity & Case Studies (Week 5)
- **Deliverables:** 5-seed runs for 5 ablations (`w/o Kinematic Teacher`, `w/o Soft Nested Prism`, `w/o Category Dwell Floors`, `MSE instead of InfoNCE`, `4-Class TMPH instead of Continuous KinAux`), temperature/speed sensitivity sweep, and qualitative urban map case studies.
- **GATE 3:** Every retained module demonstrates positive marginal value on at least one primary axis; any neutral/harmful component is pruned and the model simplified before manuscript writing.

### Phase 4: Automated Artifacts & Manuscript First Draft (Weeks 6–7)
- **Deliverables:** `scripts/build_latex_tables.py`, `scripts/build_figures.py` (6 publication-grade 300-DPI vector PDFs), and complete 10-page ACM `acmart` LaTeX first draft in `paper/main.tex`.
- **GATE 4:** 100% of paper tables and figures compile programmatically from clean `runs/*/manifest.json` artifacts; zero manual transcription of numbers.

---

## 5. Explicit Non-Goals (Scope Guardrails)
To prevent scope creep and keep the paper laser-focused:
- **No Seasonal / Weather OOD Splits:** Explicitly retired; timestamp kinematics exist natively inside every check-in sequence without external weather API noise.
- **No Cross-City Zero-Shot Transfer in v1:** Single-city $k$-core catalogs keep POI semantics and transition manifolds cleanly identifiable; cross-city transfer is reserved for Future Work.
- **No LLM / Foundation-Model Agent Baselines:** Out of scope due to differing compute/data regimes (discussed concisely in Related Work).
- **No Adversarial GRL Modules:** Permanently excluded.

---

## 6. Compute & Resource Budget
- **Hardware:** Single Colab T4 (16 GB) or L4 (24 GB) GPU, FP16 mixed precision, batch size 64.
- **Estimated Total Compute:** ~10–14 GPU-hours across Gate 0, 10 baselines, `STP-PKD`, and 5 ablations (5 seeds × 3 cities), protected by epoch-level Google Drive checkpointing.