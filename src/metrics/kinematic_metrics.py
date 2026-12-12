"""
src/metrics/kinematic_metrics.py — Physical & Kinematic Feasibility Metrics

Owner: Antigravity (Implementation)
Status: Minimal stubs for test_invariants.py to import

All PVR (Prism Violation Rate) metrics check whether a generated route can 
physically be traversed within the query's time budget B at city-calibrated 
kinematic pacing (v_ref, v_cap, tau_hop_p10, tau_cat_p25).
"""

from math import radians, sin, cos, sqrt, atan2
from typing import List, Tuple, Dict, Union
import numpy as np


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Haversine distance between two GPS coordinates (in km).
    
    Args:
        lat1, lon1: First point (degrees)
        lat2, lon2: Second point (degrees)
    
    Returns:
        Distance in kilometers
    """
    R = 6371.0  # Earth radius in km
    
    lat1_rad, lon1_rad = radians(lat1), radians(lon1)
    lat2_rad, lon2_rad = radians(lat2), radians(lon2)
    
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = sin(dlat / 2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon / 2)**2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))
    
    return R * c


def pvr_kin(pred_route: List[Tuple[float, float]], 
            query: Dict, 
            calib: Dict) -> int:
    """
    PVR-Kinematic: Primary prism violation rate (model-agnostic).
    
    Checks if generated route can be traversed within budget B at city-calibrated
    pace v_ref (75th percentile train hop speed) plus minimum per-hop overhead 
    tau_hop_p10 (10th percentile train Δt_i).
    
    Formula:
        PVR-Kin = I[ D(route) / v_ref + (N-2) * tau_hop_p10 > B ]
    
    Args:
        pred_route: List of (lat, lon) tuples [(lat_1, lon_1), ..., (lat_N, lon_N)]
        query: Dict with keys {'budget_sec', 'N'}
        calib: Dict with keys {'v_ref_kmh', 'tau_hop_p10_sec'}
    
    Returns:
        1 if violated, 0 if feasible
    """
    if len(pred_route) < 2:
        return 0
    
    # Compute total Haversine path length (km)
    D_hat = sum(haversine(pred_route[i][0], pred_route[i][1], 
                          pred_route[i+1][0], pred_route[i+1][1]) 
                for i in range(len(pred_route) - 1))
    
    # Travel time at v_ref (seconds)
    travel_time = (D_hat / calib['v_ref_kmh']) * 3600
    
    # Per-hop overhead (N-2 intermediate POIs)
    overhead = (query['N'] - 2) * calib['tau_hop_p10_sec']
    
    # Check violation
    return int(travel_time + overhead > query['budget_sec'])


def pvr_act(pred_route: List[Tuple[float, float]], 
            pred_cats: List[int],
            query: Dict, 
            calib: Dict) -> int:
    """
    PVR-Activity: Category-dwell prism violation (when has_categories=True).
    
    Adds Train-calibrated 25th-percentile category dwell floors for predicted 
    intermediate venues to the kinematic feasibility check.
    
    Formula:
        PVR-Act = I[ D(route) / v_ref + sum(tau_cat_p25[c_i]) > B ]
    
    Args:
        pred_route: List of (lat, lon) tuples
        pred_cats: List of category IDs [c_1, ..., c_N]
        query: Dict with keys {'budget_sec', 'N'}
        calib: Dict with keys {'v_ref_kmh', 'tau_cat_p25_sec'}
    
    Returns:
        1 if violated, 0 if feasible
    """
    if len(pred_route) < 2 or len(pred_cats) != len(pred_route):
        return 0
    
    # Compute total Haversine path length (km)
    D_hat = sum(haversine(pred_route[i][0], pred_route[i][1], 
                          pred_route[i+1][0], pred_route[i+1][1]) 
                for i in range(len(pred_route) - 1))
    
    # Travel time at v_ref (seconds)
    travel_time = (D_hat / calib['v_ref_kmh']) * 3600
    
    # Category dwell time for intermediate POIs (exclude endpoints)
    tau_cat_p25 = calib.get('tau_cat_p25_sec', {})
    dwell_time = sum(tau_cat_p25.get(pred_cats[i], 0.0) 
                     for i in range(1, len(pred_route) - 1))
    
    # Check violation
    return int(travel_time + dwell_time > query['budget_sec'])


def pvr_strict(pred_route: List[Tuple[float, float]], 
               query: Dict, 
               calib: Dict) -> int:
    """
    PVR-Strict: Pure teleportation lower bound (v_cap).
    
    Checks if generated route violates even at maximum physically plausible speed 
    v_cap (95th percentile train hop speed, clipped [15.0, 80.0] km/h).
    
    Formula:
        PVR-Strict = I[ D(route) / v_cap > B ]
    
    Args:
        pred_route: List of (lat, lon) tuples
        query: Dict with keys {'budget_sec'}
        calib: Dict with keys {'v_cap_kmh'}
    
    Returns:
        1 if violated, 0 if feasible
    """
    if len(pred_route) < 2:
        return 0
    
    # Compute total Haversine path length (km)
    D_hat = sum(haversine(pred_route[i][0], pred_route[i][1], 
                          pred_route[i+1][0], pred_route[i+1][1]) 
                for i in range(len(pred_route) - 1))
    
    # Travel time at v_cap (seconds)
    travel_time_strict = (D_hat / calib['v_cap_kmh']) * 3600
    
    # Check violation
    return int(travel_time_strict > query['budget_sec'])


def time_mae(pred_times: List[int], gold_times: List[int]) -> float:
    """
    Intermediate arrival-time error (in minutes).
    
    Computes MAE on intermediate timestamps seq[1:-1], excluding endpoints.
    
    Args:
        pred_times: Predicted Unix timestamps [t_1, ..., t_N]
        gold_times: Ground-truth Unix timestamps [t_1, ..., t_N]
    
    Returns:
        Time-MAE in minutes (↓ better)
    """
    if len(pred_times) < 3 or len(gold_times) < 3:
        return 0.0
    
    # Extract intermediate times (exclude endpoints)
    pred_inner = np.array(pred_times[1:-1])
    gold_inner = np.array(gold_times[1:-1])
    
    # MAE in minutes
    mae_sec = np.mean(np.abs(pred_inner - gold_inner))
    return mae_sec / 60.0


def constant_velocity_interpolation(pred_route: List[Tuple[float, float]], 
                                   query: Dict) -> List[int]:
    """
    Constant-velocity distance-proportional time interpolation (clock-free baselines).
    
    For baselines without internal clock, impute intermediate timestamps via:
        t_i = t_1 + B * (cumulative_distance_to_i / total_distance)
    
    Fallback to uniform spacing if total_distance < 1e-4 km.
    
    Args:
        pred_route: List of (lat, lon) tuples
        query: Dict with keys {'t_s', 't_e', 'budget_sec'}
    
    Returns:
        Interpolated timestamps [t_1, ..., t_N]
    """
    if len(pred_route) < 2:
        return []
    
    t_s = query['t_s']
    B = query['budget_sec']
    N = len(pred_route)
    
    # Compute cumulative distances
    distances = [0.0]
    for i in range(len(pred_route) - 1):
        d = haversine(pred_route[i][0], pred_route[i][1], 
                      pred_route[i+1][0], pred_route[i+1][1])
        distances.append(distances[-1] + d)
    
    total_distance = distances[-1]
    
    # If total distance negligible, use uniform spacing
    if total_distance < 1e-4:
        return [int(t_s + B * (i / (N - 1))) for i in range(N)]
    
    # Distance-proportional interpolation
    pred_times = [int(t_s + B * (distances[i] / total_distance)) for i in range(N)]
    
    return pred_times


def log_detour_mae(pred_route: List[Tuple[float, float]], 
                   gold_route: List[Tuple[float, float]],
                   query: Dict) -> float:
    """
    Log-detour MAE: measures spatial geometry fidelity (↓ better).
    
    Compares log-detour ratios:
        log_detour = log((total_distance + 0.1) / (od_distance + 0.1))
    
    Args:
        pred_route: Predicted (lat, lon) route
        gold_route: Ground-truth (lat, lon) route
        query: Dict with keys {'l_s', 'l_e'} (or compute from route endpoints)
    
    Returns:
        Absolute difference in log-detour ratios
    """
    if len(pred_route) < 2 or len(gold_route) < 2:
        return 0.0
    
    # Compute total path lengths
    D_pred = sum(haversine(pred_route[i][0], pred_route[i][1], 
                           pred_route[i+1][0], pred_route[i+1][1]) 
                 for i in range(len(pred_route) - 1))
    
    D_gold = sum(haversine(gold_route[i][0], gold_route[i][1], 
                           gold_route[i+1][0], gold_route[i+1][1]) 
                 for i in range(len(gold_route) - 1))
    
    # Compute OD distance (from first to last POI)
    od_dist = haversine(gold_route[0][0], gold_route[0][1], 
                        gold_route[-1][0], gold_route[-1][1])
    
    # Log-detour ratios (add 0.1 km to avoid log(0))
    log_detour_pred = np.log((D_pred + 0.1) / (od_dist + 0.1))
    log_detour_gold = np.log((D_gold + 0.1) / (od_dist + 0.1))
    
    return abs(log_detour_pred - log_detour_gold)
