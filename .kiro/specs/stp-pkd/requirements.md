# Requirements — STP-PKD Trip Recommendation System

**Project:** Space-Time Prism Privileged Knowledge Distillation for Physically Feasible Trip Recommendation  
**Status:** Phase 0 → Gate 0 (Pre-Implementation Spec Lock)  
**Owner:** Kiro (Spec Architect)

---

## 1. Scientific Objectives

### Primary Goal
Build a query-based trip recommendation system that improves both intermediate-POI accuracy AND physical time-budget feasibility by distilling privileged kinematic pacing trajectories alongside spatial transitions.

### Core Innovation
Exploit realized kinematic pacing traces $\Delta \mathbf{t} = \langle \Delta t_1, \dots, \Delta t_{N-1} \rangle$ as a novel source of training-time Privileged Information through:
- Dual-Stream Privileged Teacher encoding spatial-semantic + kinematic pacing
- Manifold-Preserving Student Distillation via InfoNCE contrastive + cosine loss
- Joint Internal Clock + Differentiable Soft Nested Prism Potential in decoder

---

## 2. Research Questions & Success Criteria

### RQ1: Joint Quality & Physical Feasibility
**Question:** Does STP-PKD reduce time-budget violations and arrival-time error while improving intermediate-POI accuracy over SOTA?

**Success Criteria:**
- Inner-F1 improvement OR parity vs. EKD-Trip + Cat baseline
- PVR reduction ≥ 30% on Tight-Budget queries vs. EKD-Trip + Cat
- Statistically significant Time-MAE reduction (p < 0.05, paired bootstrap)

**Proof Artifact:** Table 2 (5-seed results × 3 cities)

### RQ2: Budget-Tightness Scaling
**Question:** Do sequence recommenders degrade as budgets tighten, and does STP-PKD maintain feasibility under tight constraints?

**Success Criteria:**
- Demonstrate PVR and Inner-F1 degradation in baselines across η(Q) quartiles
- STP-PKD maintains PVR < 20% and stable Inner-F1 on Tight stratum

**Proof Artifact:** Figure 1 & Figure 4 (tightness stratification curves)

### RQ3: Cascading Kinematic PKD vs. Static Masking
**Question:** Does distilling privileged kinematic pacing + learned category dwell outperform post-hoc static ellipse filtering?

**Success Criteria:**
- Statistically significant PVR reduction: STP-PKD vs. EKD-Trip + Static Ellipse (p < 0.05)
- Time-MAE improvement maintained

**Proof Artifact:** Table 2 & Table 3 (direct comparison + spatial case study)

### RQ4: Component Attribution
**Question:** What is the marginal effect of each design pillar?

**Success Criteria:**
- Each retained module shows positive marginal value on ≥1 primary axis
- Neutral/harmful components pruned before manuscript

**Proof Artifact:** Table 4 (5-variant surgical ablation)

---

## 3. Datasets & Baselines

### Benchmark Datasets (L ≥ 5, User-Disjoint, k-Core Filtered)
1. **fsq_nyc:** Foursquare-NYC (Yang et al., 2015) — 227,428 raw check-ins, dense pedestrian + subway
2. **fsq_tky:** Foursquare-TKY (Yang et al., 2015) — 573,703 raw check-ins, dense rail + walking
3. **gowalla_ca:** Gowalla California/Nevada (SNAP) — suburban/car-dominant, category-free mode test

### Required Baseline Suite
**Heuristics:** Most-Frequent-Inner, Category-Popularity, First-Order Markov  
**Neural:** MatTrip, DeepTrip, AR-Trip, Bert-Trip  
**PKD:** EKD-Trip (vanilla), EKD-Trip + Cat, EKD-Trip + Static Ellipse

---

## 4. Evaluation Metrics

### Axis A: Intermediate-POI Accuracy (seq[1:-1] only)
- **Inner-F1:** Multiset-safe F1 on intermediate POIs (immune to duplicate exploitation)
- **Inner-Pairs-F1:** Strict relative ordering among inner POIs
- **Cat-Inner-F1:** Semantic coherence (when has_categories=True)
- **REP:** Repetition ratio (↓ better)

### Axis B: Physical & Kinematic Feasibility
- **PVR-Kinematic:** Primary prism violation rate using v_ref + τ_hop,p10
- **PVR-Activity:** Category-dwell prism violation (when has_categories=True)
- **PVR-Strict:** Pure teleportation lower bound (v_cap)
- **Time-MAE:** Intermediate arrival-time error (minutes, ↓ better)
- **Log-Detour-MAE:** Spatial geometry fidelity (↓ better)

### Statistical Testing Protocol
- **Seeds:** Gate 0 uses [42, 123, 777]; final tables use [42, 123, 777, 1024, 2026]
- **Model vs. Baseline:** Paired bootstrap (B=10,000, seed=2026) with 95% CI and p-value
- **Strata Comparisons:** Two-sided Welch's t-test + bootstrap 95% CI

---

## 5. Data Hygiene & Quality Gates

### Mandatory Data Requirements
- Minimum trajectory length: L ≥ 5 (≥3 intermediate POIs)
- Strict user-disjoint splits: train_users ∩ test_users = ∅
- Minimum test size: n_test ≥ 500 per city
- GPS teleport removal: drop hops > 120 km/h
- No-stitch k-core filtering: drop entire trajectory if any POI outside vocab

### Zero Information Leakage Contract
Student Query Encoder may ONLY receive:
- Query inputs: (l_s, t_s, l_e, t_e, N)
- Query-derivable constants: d(l_s, l_e), B = t_e - t_s, v_min(Q)
- Time context: time-of-day/day-of-week of t_s, t_e

**FORBIDDEN:** Intermediate POIs l_2...l_{N-1} and timestamps t_2...t_{N-1}

---

## 6. Phase Execution & Hard Gates

### Phase 0: Data ETL & 48-Hour Kinematic Feasibility Gate (Days 1-3)
**Deliverables:** src/data/ ETL pipeline, src/metrics/, tests/test_invariants.py

**GATE 0 (ALL 3 MUST PASS):**
1. **Real Category Dwell Signal:** Kruskal-Wallis H-test p < 0.001 AND ≥1.5× ratio between highest/lowest median category durations in ≥2 cities
2. **Real Baseline Prism Violations:** EKD-Trip + Cat exhibits PVR ≥ 15% on Tight-Budget queries OR significant Inner-F1 degradation (Δ ≥ 0.05, p < 0.01) between Loose/Tight
3. **Learnable Catalog Density:** Each city yields n_test ≥ 500 AND EKD-Trip + Cat achieves Inner-F1 ≥ 0.15

### Phase 1: Full Baseline Suite (Weeks 1-2)
**GATE 1:** Zero dirty runs, all baselines pass test_invariants.py

### Phase 2: STP-PKD Implementation & Main Runs (Weeks 3-4)
**GATE 2:** PVR reduction ≥30% on Tight, Time-MAE reduction significant, Inner-F1 parity/improvement

### Phase 3: Surgical Ablations & Sensitivity (Week 5)
**GATE 3:** Every retained module demonstrates positive marginal value

### Phase 4: Automated Artifacts & Manuscript (Weeks 6-7)
**GATE 4:** 100% of tables/figures compile from manifest.json, zero manual transcription

---

## 7. Explicit Non-Goals (Scope Guardrails)
- No seasonal/weather OOD splits
- No cross-city zero-shot transfer in v1
- No LLM/foundation-model agent baselines
- No adversarial GRL modules

---

## 8. Compute & Resource Budget
- **Hardware:** Single Colab T4 (16GB) or L4 (24GB), FP16 mixed precision, batch size 64
- **Total Compute:** ~10-14 GPU-hours across all phases
- **Checkpoint Strategy:** Epoch-level Google Drive backup for resume

---

## 9. Target Venues & Timeline
**Primary:** ACM SIGSPATIAL 2027 (Research Track, 10 pages excl. refs, deadline ~May/June 2027)  
**Primary (Double-Blind):** ACM CIKM 2027 (Sydney, Oct 25-29, deadline ~May 23, 2027)  
**Fallback:** TMLR (rolling submission March-April 2027)

---

## 10. Success Definition
A run of STP-PKD is considered successful if:
1. All 8 mandatory invariant tests pass (tests/test_invariants.py)
2. Gate 0 passes all three criteria
3. Gate 2 publishability bar is met (PVR reduction ≥30%, Time-MAE significant, Inner-F1 parity)
4. manifest.json is clean (is_dirty=false) and immutable
5. Results are statistically significant (paired bootstrap p < 0.05)
