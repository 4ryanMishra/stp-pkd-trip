# 03_TRD_STP_PKD.md — Technical Requirements & PyTorch Architecture Contract (`STP-PKD`)

**Owner:** Kiro (Architecture & Test Lock) / Antigravity (Implementation in `src/models/` & `src/train.py`)  
**Status:** Locked for Phase 1–3 Implementation (gated on Gate 0 pass)

---

## 1. Repository Module Map

```text
src/
├── data/
│   ├── category_map.py        # Deterministic 10-macro-category mapper (fsq_nyc, fsq_tky)
│   ├── etl.py                 # Raw parsing, session split, teleport split, no-stitch k-core
│   ├── calibration.py         # Train-only speed/dwell quantiles -> calibration.json
│   └── dataset.py             # PyTorch Dataset + pad collate returning explicit mask tensors
├── metrics/
│   ├── route_metrics.py       # Multiset Inner-F1, Inner-Pairs-F1, Cat-Inner-F1, REP, appendix_Full-F1
│   ├── kinematic_metrics.py   # PVR-Kin, PVR-Act, PVR-Strict, Time-MAE, Log-Detour-MAE
│   └── stats.py               # Paired bootstrap CI (B=10,000), Welch t-test, Kruskal-Wallis
├── models/
│   ├── backbone.py            # BiMambaWrapper (CUDA mamba_ssm) + explicit CPU test fallback
│   ├── embeddings.py          # Shared CheckInEmbedding (POI, Cat, cyclic time, OD distances)
│   ├── ekd_baseline.py        # Clean EKD-Trip, EKD-Trip + Cat, and EKD-Trip + Static Ellipse
│   ├── baselines_other.py     # Most-Freq, Cat-Pop, Markov-1, MatTrip, DeepTrip, AR-Trip, Bert-Trip
│   └── stp_pkd.py             # Full STP-PKD (Dual Teacher, Query Student, STGenerator, Soft Prism)
└── train.py                   # CLI entrypoint with Drive checkpoint resume + manifest.json writer