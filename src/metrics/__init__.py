"""
src/metrics/ — Evaluation Metrics for STP-PKD

Owner: Antigravity (Implementation)
Status: Placeholder (to be implemented in Phase 0)
"""

from .route_metrics import (
    inner_f1,
    inner_pairs_f1,
    cat_inner_f1,
    rep,
    appendix_full_f1,
)

from .kinematic_metrics import (
    haversine,
    pvr_kin,
    pvr_act,
    pvr_strict,
    time_mae,
    constant_velocity_interpolation,
    log_detour_mae,
)

from .stats import (
    paired_bootstrap_test,
    welch_t_test,
    kruskal_wallis_test,
)

__all__ = [
    # Route metrics
    "inner_f1",
    "inner_pairs_f1",
    "cat_inner_f1",
    "rep",
    "appendix_full_f1",
    # Kinematic metrics
    "haversine",
    "pvr_kin",
    "pvr_act",
    "pvr_strict",
    "time_mae",
    "constant_velocity_interpolation",
    "log_detour_mae",
    # Statistical tests
    "paired_bootstrap_test",
    "welch_t_test",
    "kruskal_wallis_test",
]
