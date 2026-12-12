# 04_LEDGER_AND_PAPER_BLUEPRINT.md — Run Manifests, Live Ledger & Manuscript Blueprint (`STP-PKD`)

**Owner:** Kiro (Ledger Audit, Auto-Tables, Figures & LaTeX) / Antigravity (Manifest Writer)  
**Status:** Locked — Single Source of Truth for All Reported Numbers

---

## 1. Immutable Run Manifest Schema (`runs/<run_id>/manifest.json`)

Every training or evaluation execution MUST emit a manifest file at `runs/<run_id>/manifest.json` alongside per-trip test predictions (`runs/<run_id>/test_predictions.parquet`) so paired bootstrap tests ($B = 10{,}000$) can be recomputed deterministically without rerunning GPUs.

`run_id` format: `<phase>_<city>_<model>_s<seed>_<YYYYMMDD_HHMMSS>`  
Example: `p2_fsq_nyc_stp_pkd_s42_20261220_143012`

```json
{
  "run_id": "p2_fsq_nyc_stp_pkd_s42_20261220_143012",
  "phase": "phase2_main",
  "git_sha": "a1b2c3d4e5f6...",
  "is_dirty": false,
  "config_path": "configs/stp_pkd_fsq_nyc.yaml",
  "config_sha256": "...",
  "city": "fsq_nyc",
  "dataset_sha256": "...",
  "calibration_sha256": "...",
  "model": "stp_pkd",
  "ablation_tag": "full",
  "seed": 42,
  "backbone": "mamba_ssm",
  "has_categories": true,
  "hardware": {
    "gpu": "NVIDIA Tesla T4",
    "fp16": true,
    "train_seconds_stage1": 184.2,
    "train_seconds_stage2": 142.8,
    "best_epoch_stage1": 34,
    "best_epoch_stage2": 29
  },
  "data_counts": {
    "n_train": 6200,
    "n_val": 880,
    "n_test": 1760,
    "vocab_size": 912,
    "k_core": 10
  },
  "learned_kinematics": {
    "alpha_prism": 0.42,
    "tau_hop_sec": 310.5,
    "mean_v_eff_kmh": 14.8,
    "tau_cat_sec": {"1": 1420.0, "2": 610.0, "4": 2150.0, "7": 240.0}
  },
  "metrics": {
    "overall": {
      "inner_f1": 0.0,
      "inner_pairs_f1": 0.0,
      "cat_inner_f1": 0.0,
      "rep": 0.0,
      "pvr_kin": 0.0,
      "pvr_act": 0.0,
      "pvr_strict": 0.0,
      "time_mae_min": 0.0,
      "log_detour_mae": 0.0,
      "appendix_full_f1": 0.0
    },
    "strata": {
      "loose": {"n": 0, "inner_f1": 0.0, "pvr_kin": 0.0, "pvr_act": 0.0, "time_mae_min": 0.0},
      "moderate": {"n": 0, "inner_f1": 0.0, "pvr_kin": 0.0, "pvr_act": 0.0, "time_mae_min": 0.0},
      "tight": {"n": 0, "inner_f1": 0.0, "pvr_kin": 0.0, "pvr_act": 0.0, "time_mae_min": 0.0}
    }
  },
  "predictions_path": "runs/p2_fsq_nyc_stp_pkd_s42_20261220_143012/test_predictions.parquet",
  "checkpoint_path": "drive/stp_pkd_ckpts/p2_fsq_nyc_stp_pkd_s42/best.pt"
}