"""
src/metrics/stats.py — Statistical Testing Protocol

Owner: Antigravity (Implementation)
Status: Minimal stubs for test_invariants.py to import

Implements paired bootstrap (B=10,000) for model vs. baseline comparisons,
Welch's t-test for stratum comparisons, and Kruskal-Wallis H-test for 
Gate 0 category dwell signal verification.
"""

import numpy as np
from typing import List, Dict, Tuple
from scipy import stats


def paired_bootstrap_test(model_scores: np.ndarray, 
                         baseline_scores: np.ndarray,
                         n_bootstrap: int = 10000, 
                         seed: int = 2026) -> Tuple[float, float, float]:
    """
    Paired bootstrap test with 95% confidence interval and p-value.
    
    Uses trip-level seed-averaged scores and resamples deltas:
        d_j = model_scores[j] - baseline_scores[j]
    
    Args:
        model_scores: Array of per-trip model scores [n_trips]
        baseline_scores: Array of per-trip baseline scores [n_trips]
        n_bootstrap: Number of bootstrap resamples (default 10,000)
        seed: Random seed for reproducibility (default 2026)
    
    Returns:
        (ci_low, ci_high, p_value): 95% CI bounds and two-sided p-value
    """
    assert len(model_scores) == len(baseline_scores), \
        "Model and baseline must have same number of trips"
    
    # Compute deltas (paired differences)
    deltas = model_scores - baseline_scores
    
    # Bootstrap resampling
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        np.mean(rng.choice(deltas, size=len(deltas), replace=True))
        for _ in range(n_bootstrap)
    ])
    
    # 95% Confidence Interval
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    
    # Two-sided p-value (proportion of resamples with opposite sign)
    p_value = 2 * min(np.mean(boot_means >= 0), np.mean(boot_means <= 0))
    
    return ci_low, ci_high, p_value


def welch_t_test(scores_a: np.ndarray, 
                 scores_b: np.ndarray) -> Tuple[float, float]:
    """
    Welch's t-test for comparing disjoint strata (e.g., Loose vs. Tight budgets).
    
    Args:
        scores_a: Array of scores from stratum A [n_a]
        scores_b: Array of scores from stratum B [n_b]
    
    Returns:
        (t_statistic, p_value): Welch's t-statistic and two-sided p-value
    """
    t_stat, p_value = stats.ttest_ind(scores_a, scores_b, equal_var=False)
    return t_stat, p_value


def kruskal_wallis_test(groups_dict: Dict[str, np.ndarray]) -> Tuple[float, float, Dict[str, float]]:
    """
    Kruskal-Wallis H-test for non-parametric ANOVA across multiple groups.
    
    Used in Gate 0 to test whether inter-checkin intervals Δt_i differ 
    significantly across POI categories (p < 0.001 required).
    
    Args:
        groups_dict: Dict mapping group_name -> array of samples
                     e.g., {'Food': [300, 450, ...], 'Museum': [1200, 1500, ...]}
    
    Returns:
        (H_statistic, p_value, medians_dict): H-statistic, p-value, and per-group medians
    """
    # Extract groups and labels
    groups = list(groups_dict.values())
    labels = list(groups_dict.keys())
    
    # Kruskal-Wallis H-test (scipy expects unpacked groups)
    H_stat, p_value = stats.kruskal(*groups)
    
    # Compute per-group medians
    medians = {label: np.median(group) for label, group in groups_dict.items()}
    
    return H_stat, p_value, medians
