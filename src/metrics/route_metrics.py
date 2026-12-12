"""
src/metrics/route_metrics.py — Route Accuracy Metrics (Intermediate-POI Focus)

Owner: Antigravity (Implementation)
Status: Minimal stubs for test_invariants.py to import

All metrics evaluate strictly on intermediate POIs seq[1:-1] (excluding endpoints)
to avoid endpoint inflation (40% artificial boost on N=5 trips).
"""

from collections import Counter
from typing import List, Union
from math import comb


def inner_f1(pred: List[Union[str, int]], gold: List[Union[str, int]]) -> float:
    """
    Multiset-safe F1 on intermediate POIs seq[1:-1].
    
    Uses Counter to block duplicate-POI exploitation:
    - Predicting [X, X, X] when gold=[X, Y, Z] scores 1/3, NOT 1.0
    
    Args:
        pred: Predicted route [l_1, l_2, ..., l_N]
        gold: Ground-truth route [l_1, l_2, ..., l_N]
    
    Returns:
        Inner-F1 score ∈ [0, 1]
    """
    if len(pred) < 3 or len(gold) < 3:
        return 0.0
    
    # Extract intermediate POIs (exclude endpoints)
    A = gold[1:-1]
    A_hat = pred[1:-1]
    
    if len(A) == 0:
        return 0.0
    
    # Multiset (Counter) logic
    C_A = Counter(A)
    C_A_hat = Counter(A_hat)
    
    # True Positives: min(count_gold, count_pred) for each POI
    tp = sum(min(C_A[x], C_A_hat[x]) for x in set(A) | set(A_hat))
    
    # Since |A| = |A_hat| (same length), multiset Precision = Recall = F1
    return tp / len(A)


def inner_pairs_f1(pred: List[Union[str, int]], gold: List[Union[str, int]]) -> float:
    """
    Strict relative ordering F1 among intermediate POIs.
    
    Constructs ordered index-pair multisets strictly within seq[1:-1]:
    - If pred reverses all distinct inner POIs of gold, score = 0.0
    
    Args:
        pred: Predicted route [l_1, l_2, ..., l_N]
        gold: Ground-truth route [l_1, l_2, ..., l_N]
    
    Returns:
        Inner-Pairs-F1 score ∈ [0, 1]
    """
    if len(pred) < 3 or len(gold) < 3:
        return 0.0
    
    # Extract intermediate POIs
    A = gold[1:-1]
    A_hat = pred[1:-1]
    
    if len(A) < 2:
        return 0.0
    
    # Construct ordered index-pair multisets (exclude self-pairs where A[a] == A[b])
    P_A = Counter((A[a], A[b]) for a in range(len(A)) for b in range(a+1, len(A)) if A[a] != A[b])
    P_A_hat = Counter((A_hat[a], A_hat[b]) for a in range(len(A_hat)) for b in range(a+1, len(A_hat)) if A_hat[a] != A_hat[b])
    
    # True Positives: min(count_gold, count_pred) for each pair
    tp_pairs = sum(min(P_A[p], P_A_hat[p]) for p in set(P_A) | set(P_A_hat))
    
    # Denominator: total possible distinct pairs (binomial coefficient C(m, 2))
    denom = comb(len(A), 2)
    
    return tp_pairs / denom if denom > 0 else 0.0


def cat_inner_f1(pred_cats: List[int], gold_cats: List[int]) -> float:
    """
    Semantic coherence: apply inner_f1 to category sequences.
    
    Args:
        pred_cats: Predicted category IDs [c_1, c_2, ..., c_N]
        gold_cats: Ground-truth category IDs [c_1, c_2, ..., c_N]
    
    Returns:
        Cat-Inner-F1 score ∈ [0, 1]
    """
    return inner_f1(pred_cats, gold_cats)


def rep(pred: List[Union[str, int]]) -> float:
    """
    Repetition ratio (↓ better): measures route diversity.
    
    REP = 1 - |set(pred)| / |pred|
    - REP = 0.0: all POIs distinct (best)
    - REP = 1.0: all POIs same (worst)
    
    Args:
        pred: Predicted route [l_1, l_2, ..., l_N]
    
    Returns:
        Repetition ratio ∈ [0, 1]
    """
    if len(pred) == 0:
        return 0.0
    return 1.0 - len(set(pred)) / len(pred)


def appendix_full_f1(pred: List[Union[str, int]], gold: List[Union[str, int]]) -> float:
    """
    Full-sequence F1 (including endpoints) — SECONDARY COMPARABILITY ONLY.
    
    **WARNING:** This metric is logged with 'appendix_' prefix and PROHIBITED 
    from headline claims due to endpoint inflation (40% artificial boost on N=5).
    
    Args:
        pred: Predicted route [l_1, l_2, ..., l_N]
        gold: Ground-truth route [l_1, l_2, ..., l_N]
    
    Returns:
        Full-sequence F1 score ∈ [0, 1]
    """
    if len(pred) == 0 or len(gold) == 0:
        return 0.0
    
    # Multiset logic on FULL sequence (seq[0:])
    C_pred = Counter(pred)
    C_gold = Counter(gold)
    
    tp = sum(min(C_gold[x], C_pred[x]) for x in set(pred) | set(gold))
    
    return tp / len(gold)
