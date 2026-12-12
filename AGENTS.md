# AGENTS.md — Scientific Constitution for `STP-PKD`

Read this entire file before proposing code, running scripts, or editing documentation. Every agent operating in this repository is bound by these rules.

## 1. Project Identity
- **Project:** `STP-PKD` — *Space-Time Prism Privileged Knowledge Distillation for Physically Feasible Trip Recommendation*
- **Core Thesis:** Multi-stop trip queries $Q = (l_s, t_s, l_e, t_e, N)$ impose cascading, dynamically shrinking space-time constraints that depend on unobserved intermediate travel and dwell times. By distilling privileged kinematic pacing trajectories $(\Delta t_1, \dots, \Delta t_{N-1})$ alongside spatial transitions into a query encoder and decoding via a differentiable Soft Nested Space-Time Prism potential, `STP-PKD` improves both intermediate-POI accuracy and physical time-budget feasibility.
- **Tone & Positioning:** Constructive scientific advancement. Credit `EKD-Trip` (AAAI 2026) as the foundational PKD baseline. Never frame code comments or manuscript prose as personal critiques of prior authors.

## 2. Role Separation (Strict Lanes)
- **Kiro (Architect, Auditor & Manuscript Lead):**
  - Owns `AGENTS.md`, `docs/*`, `.kiro/specs/*`, `tests/test_invariants.py`, `scripts/build_latex_tables.py`, `scripts/build_figures.py`, and `paper/*`.
  - Reviews Antigravity diffs for data leakage, metric violations, and tensor-shape drift before approving Colab runs.
  - NEVER writes numbers manually into paper prose or LaTeX tables; all reported metrics must compile directly from immutable `runs/*/manifest.json` files.
- **Antigravity (PyTorch Systems & Benchmark Engineer):**
  - Owns `src/data/*`, `src/models/*`, `src/metrics/*`, `scripts/phase0_kinematic_gate.py`, `scripts/train_*.py`, and `configs/*.yaml`.
  - NEVER modifies `tests/test_invariants.py` to make a failing test pass.
  - NEVER alters metric definitions (`src/metrics/`) without an explicit spec update in `docs/02_DATA_AND_METRICS_SPEC.md`.
- **Colab GPU Runner (Immutable Execution):**
  - All experiments execute via versioned CLI entrypoints (`python -m src.train --config configs/... --seed ...`). No interactive notebook-cell hacking.

## 3. Non-Negotiable Scientific Guardrails
1. **No Endpoint-Inflated Primary Metrics:**
   - Primary route accuracy MUST be evaluated strictly on intermediate POIs `seq[1:-1]` (`Inner-F1`, `Inner-Pairs-F1`, `Category-Inner-F1`, `REP`).
   - Primary physical realism MUST report `PVR` (Prism Violation Rate) and `Time-MAE` (minutes), stratified by budget tightness $\eta(Q)$.
   - Full-sequence F1 (`seq[0:]`) may only be logged as a secondary appendix comparability column, NEVER as a headline claim.
2. **Strict Data Hygiene & Statistical Power:**
   - Minimum trajectory length: $L \ge 5$ ($\ge 3$ intermediate POIs).
   - Strict user-disjoint train / val / test splits (`set(train_users) & set(test_users) == empty`).
   - Minimum test split size: $n_{\text{test}} \ge 500$ trajectories per city (exception: Gate 0 audit diagnostics only).
   - Remove physically corrupted GPS teleports ($> 120$ km/h) during ETL and log exact dropped row counts.
3. **Zero Information Leakage Into Student:**
   - The Student Query Encoder may ONLY receive $(l_s, t_s, l_e, t_e, N)$ and query-derivable constants ($d(l_s, l_e)$, $B = t_e - t_s$, $v_{\min}(Q)$, time-of-day/day-of-week of $t_s, t_e$).
   - Intermediate POIs $l_2 \dots l_{N-1}$ and intermediate timestamps $t_2 \dots t_{N-1}$ are strictly privileged Teacher-only inputs during training and MUST NOT touch the Student forward pass.
4. **Zero-Init Parity Contract:**
   - At epoch 0 of Stage 2, the learnable prism weight $\alpha_{\text{prism}}$ MUST initialize to `0.0` so initial Stage 2 logits match the frozen Stage 1 generator within `1e-5`.
5. **Test-First Gate:**
   - No training run is valid unless `pytest tests/test_invariants.py` passes with 0 failures on the exact commit.
6. **Multi-Seed & Statistical Rigor:**
   - Gate 0 feasibility runs use 3 seeds (`42, 123, 777`).
   - All final paper tables use 5 seeds (`42, 123, 777, 1024, 2026`) with mean, std, and paired bootstrap 95% confidence intervals ($B = 10,000$ resamples).
7. **Immutable Run Manifests & Ledger Discipline:**
   - Every training run MUST save `runs/<run_id>/manifest.json` recording `git_sha`, `is_dirty`, `config_sha256`, `dataset_sha256`, `seed`, `metrics`, and `predictions_path`, plus epoch-level checkpoint resume support.
   - Any run with `"is_dirty": true` is strictly barred from paper tables.
   - Every completed run (including failed hypotheses) MUST append one row to `docs/04_EXPERIMENT_LEDGER.md`. Never delete negative runs.
8. **Hard Phase Gates:**
   - Do NOT implement `STP-PKD` (Phase 2) until Gate 0 (`scripts/phase0_kinematic_gate.py`) passes all three criteria defined in `docs/01_RESEARCH_PRD.md`.

## 4. Coding Style Standards
- Clean, minimal, readable PyTorch with explicit shape comments (`# [B, L, D]`) on every forward method.
- No silent fallbacks or swallowed exceptions; raise explicit `AssertionError` on NaN losses, empty batches, or shape mismatches.
- Deterministic seeding across Python, NumPy, and PyTorch (`torch.use_deterministic_algorithms(False)` with fixed CuDNN seed + explicit seed logging).