# 02_DATA_AND_METRICS_SPEC.md — Data ETL, Calibration & Evaluation Specification (`STP-PKD`)

**Owner:** Kiro (Spec Lock) / Antigravity (Implementation in `src/data/` & `src/metrics/`)  
**Status:** Locked for Phase 0 (`Gate 0`)

---

## 1. Raw Dataset Sources & Acquisition

All three benchmark cities are built from public LBSN check-in logs stored locally under `data/raw/` (gitignored) and compiled into immutable Parquet artifacts under `data/processed/<city>/`.

| City Key | Source Dataset | Raw File Expected | Local Timezone | POI Categories | Urban Mobility Regime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fsq_nyc` | Foursquare-NYC (Yang et al., TSMC 2015) | `data/raw/dataset_TSMC2014_NYC.txt` | `America/New_York` (or row `tz_offset`) | Yes (`venue_category_name`) | Dense pedestrian + subway |
| `fsq_tky` | Foursquare-TKY (Yang et al., TSMC 2015) | `data/raw/dataset_TSMC2014_TKY.txt` | `Asia/Tokyo` (or row `tz_offset`) | Yes (`venue_category_name`) | Dense rail + walking hubs |
| `gowalla_ca` | Gowalla (Cho et al., KDD 2011; SNAP) filtered to California/Nevada bbox | `data/raw/loc-gowalla_totalCheckins.txt` | `America/Los_Angeles` | No (`has_categories=False`) | Suburban / car-dominant |

### Bounding Box & Raw Parsing Rules
- **`fsq_nyc` / `fsq_tky`:** Tab-separated (`latin-1` encoding), columns: `user_id, poi_id, cat_id, cat_name, lat, lon, tz_offset_min, utc_time`. Convert `utc_time` + `tz_offset_min` to exact Unix epoch (`ts_utc`) and local timestamp (`ts_local`).
- **`gowalla_ca`:** Tab-separated, columns: `user_id, iso_utc_time, lat, lon, poi_id`. Filter to California/Nevada bounding box: `lat in [32.5, 42.0]` and `lon in [-124.5, -114.0]`. Convert `iso_utc_time` to `America/Los_Angeles` local time.
- **Category-Free Generalization Mode (`gowalla_ca`):** Because SNAP Gowalla lacks venue categories, set `cat_id = 0` (`UNK`) and `has_categories = False`. On `gowalla_ca`, `STP-PKD` automatically disables category embeddings and collapses per-category dwell floors $\bar{\tau}_c$ to a single learned scalar $\bar{\tau}_{\text{global}}$—directly testing whether kinematic PKD still wins when semantic labels are absent.

### Coarse Semantic Category Mapping (`fsq_nyc` & `fsq_tky`)
Map raw fine-grained Foursquare `cat_name` strings (~250 labels) deterministically via `src/data/category_map.py` into **10 macro-categories** (matching Foursquare's canonical venue taxonomy) so per-category dwell floors $\bar{\tau}_c$ have high statistical support:
`0: UNK/Other`, `1: Food & Dining`, `2: Cafe & Coffee`, `3: Nightlife & Bar`, `4: Arts & Museum`, `5: Outdoors & Park`, `6: Shop & Service`, `7: Travel & Transport`, `8: Professional & Campus`, `9: Entertainment & Sports`.
*(Log exact coverage % of rows mapped to categories 1–9; target $\ge 90\%$.)*

---

## 2. Deterministic Trip Segmentation & Kinematic Cleaning

Every step below MUST log exact before/after counts into `data/processed/<city>/etl_report.json`.

1. **Coordinate Sanity:** Drop rows with NaN coordinates, `(lat == 0, lon == 0)`, or `|lat| > 90` / `|lon| > 180`.
2. **Sort:** Order strictly by `(user_id ASC, ts_utc ASC)`.
3. **Consecutive Duplicate Collapse:** Within each user's timeline, if consecutive check-ins share the same `poi_id` within $\le 6$ hours, collapse them into a **single check-in keeping the earliest arrival timestamp** (prevents zero-distance self-loops while preserving true visit start time).
4. **Session Segmentation:** Start a new trajectory whenever the inter-check-in gap $\Delta t_i = t_{i+1} - t_i$ satisfies $\Delta t_i > 21,600\text{ s}$ (6 hours).
   - *Minimum hop gap:* Drop any check-in occurring $< 60\text{ s}$ after the previous check-in (eliminates simultaneous multi-app spam and division-by-zero velocities).
5. **GPS Teleport Removal:** Compute exact Haversine distance $d_i = d(l_i, l_{i+1})$ (in km) and implied speed $v_i = d_i / (\Delta t_i / 3600)$ (in km/h) for every hop.
   - If any hop has $v_i > 120.0\text{ km/h}$, **split the trajectory at that hop** (do NOT bridge across a teleport).
6. **Trip Duration & Length Filter:** Retain only trajectories satisfying:
   - Length $L \ge 5$ ($\ge 3$ intermediate POIs; also cap extreme outliers at $L \le 20$ to bound Mamba sequence padding).
   - Total duration $B = t_N - t_1 \in [1800\text{ s}, 64800\text{ s}]$ (30 minutes to 18 hours).
   - At least 3 distinct POIs visited (`len(set(poi_ids)) >= 3`).
7. **No-Stitch $k$-Core POI Filtering (CRITICAL):**
   - Count POI frequency across the valid $L \ge 5$ pool and select active vocabulary $\mathcal{V}_k = \{l : \text{count}(l) \ge k\}$.
   - **Rule:** If *any* POI inside a trajectory falls outside $\mathcal{V}_k$, **DROP the entire trajectory**.
   - **NEVER remove a single middle POI and stitch its neighbors together**—stitching destroys the true inter-check-in time $\Delta t_i$ and fabricates impossible travel speeds.
   - During **Gate 0**, sweep $k \in \{5, 10, 15, 20\}$ and freeze the single $k^*$ per city that satisfies:
     - Active vocabulary $|\mathcal{V}_{k^*}| \in [300, 2500]$
     - User-disjoint test size $n_{\text{test}} \ge 500$
     - Baseline `EKD-Trip + Cat` achieves `Inner-F1` $\ge 0.15$.

---

## 3. Strict User-Disjoint Splits

1. Group filtered trajectories by `user_id`.
2. Sort users by trajectory count and perform **stratified user-level partitioning** (fixed seed `2026`) into:
   - **Train:** 70% of users
   - **Val:** 10% of users
   - **Test:** 20% of users
3. **Mandatory Hard Assertions:**
   - `assert len(train_users & val_users) == 0`
   - `assert len(train_users & test_users) == 0`
   - `assert len(val_users & test_users) == 0`
   - `assert len(test_trips) >= 500`
4. **Cold-POI Handling:** Build the integer POI vocabulary (`0: PAD`, `1: GO`, `2..|V|+1: POIs`) strictly from `Train` POIs; drop any Val/Test trajectory containing a POI unseen in `Train` and log exact count in `etl_report.json`.

---

## 4. Processed Parquet & Metadata Schema

Save split files to `data/processed/<city>/{train,val,test}.parquet`, `poi_table.parquet`, and `calibration.json` (plus SHA-256 hash stored in `dataset_sha256`).

### `{train,val,test}.parquet` Columns
| Column | Dtype | Description |
| :--- | :--- | :--- |
| `trip_id` | `string` | Deterministic ID: `<city>_<user_id>_<seq_idx>` |
| `user_id` | `string` | Anonymized user identifier |
| `length` | `int32` | Number of POIs $N \ge 5$ |
| `poi_ids` | `list<int32>` | Encoded POI IDs $[l_1, \dots, l_N]$ |
| `cat_ids` | `list<int32>` | Macro-category IDs $[c_1, \dots, c_N]$ (`0` for `gowalla_ca`) |
| `lats` / `lons` | `list<float32>` | WGS-84 coordinates |
| `ts_utc` | `list<int64>` | Unix timestamps (seconds) $[t_1, \dots, t_N]$ |
| `local_hour` | `list<int32>` | Local hour of day $[0..23]$ for each check-in |
| `day_of_week` | `int32` | Start day of week $[0..6]$ |
| `dt_sec` | `list<float32>` | Privileged inter-check-in intervals $[\Delta t_1, \dots, \Delta t_{N-1}]$ (length $N-1$) |
| `hop_dist_km` | `list<float32>` | Privileged Haversine hop distances $[d_1, \dots, d_{N-1}]$ (length $N-1$) |
| `budget_sec` | `float32` | Query total time budget $B = t_N - t_1$ |
| `od_dist_km` | `float32` | Direct Haversine distance $d(l_1, l_N)$ |
| `tightness_eta` | `float32` | Query budget tightness $\eta(Q)$ (computed using Train-only `calibration.json`) |

---

## 5. Train-Only Kinematic Speed Calibration (`calibration.json`)

All physical constants MUST be estimated **strictly from `train.parquet`** to guarantee zero test leakage:

1. Compute every training hop's distance $d_i$ (km), duration $\Delta t_i$ (hours), and realized hop speed $v_i = d_i / \Delta t_i$ (km/h) over non-zero spatial hops ($d_i \ge 0.05\text{ km}$).
2. Extract city kinematic quantiles saved to `calibration.json`:
   - `v_walk_kmh`: `5.0` (universal pedestrian floor)
   - `v_p50_kmh`: 50th percentile of train hop speeds
   - `v_ref_kmh`: **75th percentile** of train hop speeds (city-specific typical urban transit/travel pace)
   - `v_cap_kmh`: **95th percentile** of train hop speeds, clipped to `[15.0, 80.0]` km/h (physical travel ceiling)
   - `tau_hop_p10_sec`: 10th percentile of train $\Delta t_i$ (minimum per-stop activity overhead, typically 5–15 min)
   - `tau_cat_p25_sec[c]`: 25th percentile of train outgoing inter-check-in interval $\Delta t_i$ from category $c$ (used ONLY for the empirical activity-feasibility audit metric `PVR-Activity`, NEVER leaked into test labels)
   - `d_max_km`: 99th percentile of pairwise POI distances in `poi_table.parquet` (for distance normalization).

### Query Budget Tightness $\eta(Q)$ (Loop-Safe Definition)
To handle both point-to-point trips ($l_s \neq l_e$) and loop trips ($l_s = l_e$ where $d(l_s, l_e) = 0$), define query tightness strictly from query inputs $Q$ and Train-only constants:

$$\eta(Q) = \frac{d(l_s, l_e) / v_{\text{ref}} + (N - 1)\,\tau_{\text{hop}, p10}}{B}$$

Stratify `test.parquet` into quartiles of $\eta(Q)$:
- **Loose:** Bottom 25% ($\eta \le Q_1$)
- **Moderate:** Middle 50% ($Q_1 < \eta < Q_3$)
- **Tight:** Top 25% ($\eta \ge Q_3$) — primary stress-test stratum for RQ2.

---

## 6. Exact Closed-Form Metric Definitions (`src/metrics/`)

All route metrics evaluate a predicted sequence $\hat{tr} = \langle \hat{l}_1, \dots, \hat{l}_N \rangle$ (with $\hat{l}_1 = l_s, \hat{l}_N = l_e$) against ground truth $tr = \langle l_1, \dots, l_N \rangle$.

### Axis A: Unbiased Intermediate-POI Accuracy (Strictly `seq[1:-1]`)
Let $A = tr[1:-1]$ and $\hat{A} = \hat{tr}[1:-1]$, both of length $m = N - 2 \ge 3$.

1. **`Inner-F1` (Multiset-Safe — Immune to Duplicate-POI Exploitation):**
   Using multiset counts $C(A)$ and $C(\hat{A})$:
   $$\text{TP}_{\text{inner}} = \sum_{x \in \mathcal{V}} \min\!\big(C(A)[x],\, C(\hat{A})[x]\big), \qquad \text{Inner-F1} = \frac{\text{TP}_{\text{inner}}}{m}$$
   *(Since $|A| = |\hat{A}| = m$, multiset Precision = Recall = F1. Predicting `[x, x, x]` when $A = [x, y, z]$ yields $1/3$, strictly blocking the legacy set-precision inflation exploit.)*

2. **`Inner-Pairs-F1` (Strict Relative Ordering Among Inner POIs):**
   Construct ordered index-pair multisets strictly within $A$ and $\hat{A}$:
   $$\mathcal{P}(A) = \text{Counter}\big\{(A[a], A[b]) : 0 \le a < b < m,\; A[a] \neq A[b]\big\}$$
   $$\text{TP}_{\text{pairs}} = \sum_{p} \min\!\big(\mathcal{P}(A)[p],\, \mathcal{P}(\hat{A})[p]\big), \qquad \text{Inner-Pairs-F1} = \frac{\text{TP}_{\text{pairs}}}{\binom{m}{2}}$$
   *(If $\hat{A}$ reverses all distinct inner POIs of $A$, $\text{Inner-Pairs-F1} = 0.0$ exactly.)*

3. **`Cat-Inner-F1` (Semantic Coherence, when `has_categories=True`):**
   Apply the exact `Inner-F1` multiset formula to the macro-category sequences $[c(l) : l \in A]$ vs. $[c(l) : l \in \hat{A}]$.

4. **`REP` (Repetition Ratio ↓):**
   $$\text{REP}(\hat{tr}) = 1 - \frac{|\text{set}(\hat{tr})|}{N}$$

5. **`appendix_Full-F1` (Secondary Comparability ONLY):**
   Multiset F1 over the full length-$N$ sequence; logged with `appendix_` prefix and prohibited from headline claims.

### Axis B: Physical & Kinematic Feasibility
Let $D(\hat{tr}) = \sum_{i=1}^{N-1} d(\hat{l}_i, \hat{l}_{i+1})$ be the total Haversine path length (km) of the generated route.

1. **`PVR-Kinematic` (Primary Model-Agnostic Prism Violation Rate ↓):**
   Measures whether the generated route can physically be traversed within budget $B$ at city-calibrated pace $v_{\text{ref}}$ (plus minimum per-hop overhead $\tau_{\text{hop}, p10}$):
   $$\text{PVR-Kin}(\hat{tr}, Q) = \mathbb{I}\!\left[\frac{D(\hat{tr})}{v_{\text{ref}}} + (N - 2)\,\tau_{\text{hop}, p10} > B\right]$$

2. **`PVR-Activity` (Category-Dwell Prism Violation Rate ↓, when `has_categories=True`):**
   Adds Train-calibrated 25th-percentile category dwell floors for the predicted intermediate venues:
   $$\text{PVR-Act}(\hat{tr}, Q) = \mathbb{I}\!\left[\frac{D(\hat{tr})}{v_{\text{ref}}} + \sum_{i=2}^{N-1} \tau_{\text{cat}, p25}^{\text{train}}\!\big(c(\hat{l}_i)\big) > B\right]$$

3. **`PVR-Strict` (Pure Teleportation Lower Bound ↓):**
   $$\text{PVR-Strict}(\hat{tr}, Q) = \mathbb{I}\!\left[\frac{D(\hat{tr})}{v_{\text{cap}}} > B\right]$$

   > **Mandatory Ground-Truth Calibration Sanity Check (Run in Gate 0):** Compute `PVR-Kin`, `PVR-Act`, and `PVR-Strict` on the **real human ground-truth trajectories** in `val.parquet`. Ground-truth `PVR-Strict` MUST be $< 5\%$ and ground-truth `PVR-Kin` MUST be $\le 15\%$. If human trajectories fail a threshold at a higher rate, recalibrate `v_ref` upward (e.g., 80th/85th percentile) before freezing `calibration.json` so no feasibility metric is artificially harsh.

4. **`Time-MAE` (Intermediate Arrival-Time Error in Minutes ↓):**
   $$\text{Time-MAE} = \frac{1}{N - 2}\sum_{i=2}^{N-1} \frac{|\hat{t}_i - t_i|}{60.0}$$
   - For **`STP-PKD`**: uses the model's predicted running internal clock $\hat{t}_i$.
   - For **all clock-free baselines**: uses exact **Constant-Velocity Distance-Proportional Interpolation** along the baseline's predicted route $\hat{tr}$:
     $$\hat{t}_i^{\text{interp}} = t_1 + B \cdot \frac{\sum_{j=1}^{i-1} d(\hat{l}_j, \hat{l}_{j+1})}{D(\hat{tr}) + \epsilon}$$
     (falling back to uniform spacing $t_1 + B \cdot \frac{i-1}{N-1}$ when $D(\hat{tr}) < 10^{-4}\text{ km}$).

5. **`Log-Detour-MAE` (Spatial Geometry Fidelity ↓):**
   $$\left|\log\!\left(\frac{D(\hat{tr}) + 0.1}{d(l_1, l_N) + 0.1}\right) - \log\!\left(\frac{D(tr) + 0.1}{d(l_1, l_N) + 0.1}\right)\right|$$

---

## 7. Statistical Testing Protocol (`src/metrics/stats.py`)

- **Seeds:** Gate 0 uses `[42, 123, 777]`; final tables use `[42, 123, 777, 1024, 2026]`.
- **Model vs. Baseline Comparisons:** Compute each trip's seed-averaged score $\bar{s}_{\text{model}}(j)$ and $\bar{s}_{\text{base}}(j)$, then run a **two-sided paired bootstrap test** ($B = 10,000$ resamples, seed `2026`) on $d_j = \bar{s}_{\text{model}}(j) - \bar{s}_{\text{base}}(j)$ to report exact 95% CI and $p$-value.
- **Tight vs. Loose Stratum Comparisons:** Use **two-sided Welch's t-test** + bootstrap 95% CI on disjoint strata.
- **Gate 0 Category Dwell Test:** Run `scipy.stats.kruskal` on Train inter-check-in durations $\Delta t_i$ grouped by macro-category $c \in \{1..9\}$; log $H$-statistic, $p$-value, and `max_median / min_median` ratio.