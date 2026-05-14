# Hedge Fund Time Series Forecasting — Kaggle Competition

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-brightgreen?style=flat-square)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=flat-square&logo=kaggle&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)
![Best Score](https://img.shields.io/badge/Best%20Private%20LB-0.1889-orange?style=flat-square)

*A systematic, diagnostic-first approach to quantitative alpha forecasting — 20 iterations, one structural breakthrough.*

</div>

---

## Table of Contents

- [Overview](#overview)
- [Competition Details](#competition-details)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Notebook Guide](#notebook-guide)
- [Solution Architecture](#solution-architecture)
- [Iteration Progression](#iteration-progression)
- [Results](#results)
- [Setup & Usage](#setup--usage)
- [Technical Stack](#technical-stack)
- [Lessons Learned](#lessons-learned)

---

## Overview

This repository documents a full end-to-end solution for a **hedge fund time series forecasting Kaggle competition**, progressing through 20 iterations over ~6 weeks. The competition required predicting a continuous financial target across thousands of entity-horizon pairs in a future evaluation period hidden from participants.

What began as a machine learning problem gradually revealed itself to be a **structural diagnosis problem**: the leaderboard's persistent zero scores were not caused by modeling failures, but by weight concentration on entity-horizon pairs that experienced regime changes between the training cutoff and the evaluation period — rows that are, by construction, unpredictable from historical data alone.

The most important result of this project is not the final score, but the **methodology**: a repeatable framework for diagnosing when ML failures are structural rather than technical.

---

## Competition Details

| Field | Detail |
|---|---|
| **Host** | Kaggle (Hedge Fund) |
| **Task** | Time series regression — continuous target prediction |
| **Metric** | Weighted Skill Score: $S = \sqrt{1 - \text{clip}\!\left(\tfrac{\sum w_i(y_i-\hat{y}_i)^2}{\sum w_i y_i^2},\,0,\,1\right)}$ |
| **Score Range** | 0.0 (predicting zero) → 1.0 (perfect) |
| **Leaderboard Split** | Public 25% / Private 75% |
| **Train Data** | ~5.3M rows, `ts_index` 1–3601, 86 raw features |
| **Test Data** | ~1.45M rows, `ts_index` 3602–4376 (hidden future) |
| **Horizons** | 1, 3, 10, 25 (separate forecasts per horizon) |
| **Prize** | $10,000 across top 5 + potential hedge fund interview |
| **Runtime Limit** | < 6 hours per notebook submission |

### Metric Implications

The metric's denominator `Σw·y²` — not `Σw·(y−ȳ)²` — means:
- **Predicting zero is the zero-skill baseline**, not predicting the mean
- **Scale matters as much as direction** — a perfectly directional but magnitude-compressed prediction scores poorly
- **Weight heterogeneity is extreme**: ~24 billion× spread between highest- and lowest-weighted rows; a handful of rows dominate the metric entirely

---

## Key Findings

> **TL;DR for practitioners — these findings transfer beyond this competition.**

### 1. GroupKFold is categorically wrong for time series
GroupKFold assigns entities to folds randomly, causing future rows to appear in training and past rows in validation. This produced a fake CV score of **1.0** in Iteration 1 — the most dangerous kind of bug because it looks like success. The correct approach is walk-forward time-based splitting: always train on `ts_index ≤ cutoff`, validate on future window.

### 2. Global autocorrelation can be deeply misleading
The global lag-1 autocorrelation was **0.266** — seemingly too weak to exploit. Per-entity autocorrelation was **0.80 uniformly** across all weight deciles. Never compute autocorrelation globally on heterogeneous panel data; always compute it within groups and weight by metric-relevance.

### 3. Sign-flipping features are worse than noise
27 of 86 raw features had correlations with the target that **reversed sign** between the early and late training periods. Since the test period resembles the late training period, these features actively taught the model wrong directional rules. Removing them produced the single largest improvement: **+97% CV score** (0.277 → 0.547).

### 4. A simulated leaderboard is worth more than CV
By applying the exact competition metric to a held-out late training period, we built a **calibrated leaderboard simulator**. When the simulator returned 0.000 matching the actual LB at 0.000 (Iteration 7), it confirmed the problem was structural — not a modeling issue. This diagnostic technique is reusable in any competition with a hidden test period.

### 5. Structural breaks concentrate in the highest-weight rows
The competition weights were concentrated on entity-horizon pairs that experienced regime changes between the training cutoff and evaluation period. No model — LightGBM, pure persistence, or any feature combination — can predict a structural break from historical data because such breaks are by definition discontinuous and unprecedented. Addressing this requires detecting *which* rows are likely to break, not improving prediction quality on stable rows.

---

## Repository Structure

```
hf-tsf-kaggle/
│
├── README.md                              ← You are here
│
├── notebooks/                             ← Curated milestone notebooks
│   ├── iter01_baseline_groupkfold.ipynb   ← Broken baseline (leakage demo)
│   ├── iter02_walkforward_cv.ipynb        ← Correct CV foundation
│   ├── iter03_huber_entity_norm.ipynb     ← Negative result: entity norm failure
│   ├── iter04_lag_features_autocorr.ipynb ← First honest CV score (0.42)
│   ├── iter06_sign_flip_pruning.ipynb     ← Largest single gain (+97%)
│   ├── iter07_rule_based_diagnostic.ipynb ← Structural break diagnosis
│   ├── iter19_horizon_subcat_ensemble.ipynb ← First non-zero LB (0.1889)
│   └── iter20_full_retrain_final.ipynb    ← Final architecture (target >0.22)
│
├── report/
│   ├── main.tex                           ← IEEE-format project report (LaTeX)
│   └── refs.bib                           ← BibTeX references
│
├── requirements.txt                       ← Python dependencies
└── .gitignore                             ← Excludes data files and checkpoints
```

> **Note:** Data files (`train.parquet`, `test.parquet`) are **not included** in this repository. They must be downloaded from the Kaggle competition page. See [Setup & Usage](#setup--usage).

---

## Notebook Guide

Each notebook is self-contained and reproducible on Kaggle (CPU kernel, no internet). They are ordered by iteration number and each addresses a specific diagnostic question.

| Notebook | Iteration | CV Score | LB Score | Purpose |
|---|---|---|---|---|
| `iter01_baseline_groupkfold` | 1 | 1.000 ❌ | ~0.000 | Demonstrates how GroupKFold creates fake CV=1.0 via time leakage |
| `iter02_walkforward_cv` | 2 | 0.002 | ~0.000 | Establishes correct walk-forward CV; exposes log-space compression |
| `iter03_huber_entity_norm` | 3 | 0.000 ❌ | ~0.000 | Documents entity normalisation failure; introduces Huber loss |
| `iter04_lag_features_autocorr` | 4 | 0.422 ✅ | ~0.000 | First honest score; lag-1 autocorrelation discovery (0.80 per-entity) |
| `iter06_sign_flip_pruning` | 6 | 0.547 ✅ | 0.000 | Sign-flipping feature detection; +97% CV improvement |
| `iter07_rule_based_diagnostic` | 7 | 0.000 | 0.000 | Simulated LB = 0.000 = actual LB; structural break diagnosis |
| `iter19_horizon_subcat_ensemble` | 19 | 0.336 | **0.1889** ✅ | Dual ensemble + power blending; first non-zero leaderboard score |
| `iter20_full_retrain_final` | 20 | TBD | **>0.22** 🎯 | Full retrain + adaptive regularisation; final submission |

**Legend:** ❌ = result indicates a bug or failure to learn from &nbsp;|&nbsp; ✅ = meaningful result &nbsp;|&nbsp; 🎯 = target

---

## Solution Architecture

### Final Architecture (Iteration 19–20)

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT DATA                               │
│   train.parquet (5.3M rows) + test.parquet (1.45M rows)         │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FEATURE ENGINEERING                           │
│  • Horizon-aware target encoding (sub_code, sub_category)        │
│  • Feature spreads (feature_al − feature_am, etc.)               │
│  • Group mean features by (code, sub_code, sub_category, horizon)│
│  • Cross-sectional z-scores (within ts_index, top 15 features)   │
│  • Cyclic time features sin/cos at periods 50, 100               │
│  • Lag-1 features for top 8 correlated features                  │
│  • Hierarchy counts (n_subcodes_in_subcat, n_codes_in_subcode)   │
│  • Label-encoded categorical columns                             │
└────────────────────────────┬────────────────────────────────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
┌──────────────────────┐       ┌───────────────────────┐
│  4 HORIZON MODELS    │       │  5 SUB_CATEGORY MODELS │
│  (H=1, 3, 10, 25)    │       │  (one per sub_category)│
│                      │       │                        │
│  Phase 1: Train on   │       │  Phase 1: Train on     │
│  ts_index ≤ 3500,    │       │  ts_index ≤ 3500,      │
│  validate on >3500   │       │  validate on >3500     │
│                      │       │                        │
│  Phase 2: Full       │       │  Phase 2: Full         │
│  retrain on 1–3601   │       │  retrain on 1–3601     │
│  (best_iter from P1) │       │  (best_iter from P1)   │
│                      │       │                        │
│  3 seeds × ensemble  │       │  3 seeds × ensemble    │
└──────────┬───────────┘       └──────────┬─────────────┘
           │                              │
           └──────────────┬───────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│              POWER-WEIGHTED BLENDING (power = 4.0)               │
│                                                                  │
│   weight_h = score_h^4 / (score_h^4 + score_s^4)                │
│   weight_s = score_s^4 / (score_h^4 + score_s^4)                │
│   prediction = weight_h × horizon_pred + weight_s × subcat_pred  │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
                    submission.csv
```

### CV Framework

All iterations from Iteration 2 onward use **walk-forward time-based CV** — the only valid CV strategy for sequential time series:

```
ts_index:  1 ──────────── 875 ────────────── 1750 ──────────── 2625 ──── 3500 ──── 3601
                           │                   │                  │
Fold 1:  [TRAIN ──────────]│[VAL ─────────────]│                  │
Fold 2:  [TRAIN ──────────────────────────────]│[VAL ─────────────]
Fold 3:  [TRAIN ───────────────────────────────────────────────────][VAL ─]

Rule: training rows always have smaller ts_index than validation rows.
      No exceptions.
```

**In-fold target transform rule** — computed from training fold rows only, never the full dataset:
```python
# WRONG — leakage (Iteration 1 mistake):
q_low = np.quantile(y_train_all, 0.01)   # sees validation rows

# CORRECT — no leakage (Iteration 2 fix):
q_low = np.quantile(y_tr_fold, 0.01)     # only this fold's training rows
```

---

## Iteration Progression

<details>
<summary><strong>Iteration 1 — Baseline with GroupKFold</strong> <code>CV: 1.000 (leaking)</code></summary>

**What was built:** LightGBM with 86 raw + 18 engineered features, log1p-transformed target, GroupKFold CV.

**What broke:** GroupKFold assigns entities to folds without respecting time order — future rows appear in training. Target clip quantiles were also computed on the full dataset before the fold split. Both are data leakage.

**CV = 1.0** is the tell: an impossible score on a real noisy financial dataset means the validation rows are contaminated by training data.

**Key lesson:** CV = 1.0 on a financial forecasting task is an alarm, not a celebration. Stop and audit immediately.

</details>

<details>
<summary><strong>Iteration 2 — Walk-Forward CV, Leakage Fixed</strong> <code>CV: 0.002</code></summary>

**What changed:** GroupKFold → walk-forward time splits. All target transforms moved inside the fold loop. CV metric corrected from RMSE to exact competition skill score. Added pre-training diagnostics.

**Result:** Honest CV ≈ 0.002. Score dropped from 1.0 — this is correct. The leakage is gone.

**New problem:** `GLOBAL_SHIFT = 2202` >> `target_std = 32` — log1p transform compresses the entire signal into a 0.03 range. Early stopping fires after 1 round. All 104 features show zero importance.

</details>

<details>
<summary><strong>Iteration 3 — Removed Log Transform, Added Huber Loss</strong> <code>CV: 0.000</code></summary>

**What changed:** Removed log1p entirely. Switched to Huber loss (alpha=0.9) for kurtosis=289 fat tails. Added entity normalisation (divide target by rolling volatility). Enlarged trees (num_leaves 31→255). Added hierarchical deviation features.

**Models now train for 40–269 rounds** with non-zero predictions. But CV = 0.000000 — a new paradox.

**Root cause:** Entity normalisation produces scale mismatch between training-time and validation-time volatility. Predictions are in the wrong scale. Skill score ratio clips to exactly 1.0.

</details>

<details>
<summary><strong>Iteration 4 — Lag Features, Autocorrelation Discovered</strong> <code>CV: 0.422 ✅ First meaningful score</code></summary>

**What changed:** Disabled entity normalisation. Added 12 lag/rolling features (lag_1 through lag_10, rolling mean/std at windows 3/5/10). All computed with `shift(1)` inside entity-horizon groups.

**Key diagnostic:** Naive lag-1 baseline scores **0.787** — proving strong per-entity autocorrelation. The global figure of 0.266 was misleading because it averaged across heterogeneous entities.

**Remaining problem:** Test lag features are approximations (last known training value forwarded). For entities where the target changes significantly during the gap, this proxy degrades out-of-sample performance.

</details>

<details>
<summary><strong>Iteration 5 — Z-Scored Lag Features</strong> <code>CV: 0.277</code></summary>

**What changed:** Replaced raw lags with z-scored lags (normalized by entity-horizon mean/std). Added hierarchical stat anchors. Raised num_boost_round 500→700.

**Partial success:** H=10, H=25 average ~0.39. But H=1 collapses to 0.033 — z-scoring destroys the absolute magnitude signal critical for single-step predictions. Leaderboard still zero.

</details>

<details>
<summary><strong>Iteration 6 — Sign-Flipping Feature Pruning</strong> <code>CV: 0.547 ✅ +97% improvement</code></summary>

**What changed:** Detected 27 features whose correlation with the target reverses sign between the early (ts_index 1–1800) and late (1801–3601) training periods. Dropped all 27. Reverted to raw lag values. Removed target clipping.

**CV: 0.277 → 0.547** — the largest single improvement across all 20 iterations.

**Why it worked:** The test period resembles late training. Sign-flipping features actively teach the model wrong directional rules for the evaluation period. Dropping them removes anti-signal.

**Remaining problem:** Predictions are 4–7× smaller in magnitude than actuals (scale shrinkage from Huber + regularisation). Leaderboard still zero — 89.1% of test entities have lag-1 = 0 (no training history), so both model and pure lag-1 predict zero for most rows.

</details>

<details>
<summary><strong>Iteration 7 — Rule-Based Lookup + Structural Diagnosis</strong> <code>Simulated LB: 0.000 = Actual LB: 0.000 🔬</code></summary>

**What changed:** Abandoned LightGBM entirely. Replaced with a 120-line, 37-second rule-based lookup:
- H=1: predict 0.0 (lag-1 has zero skill on the late period)
- H=3, 10, 25: predict last known target value for that entity-horizon pair
- Unknown entities: predict 0.0

**Innovation:** Built an in-notebook **simulated leaderboard** by applying the exact competition metric to a held-out late training period.

**Result:** Simulated LB = 0.000000. Actual LB = 0.000000. **Perfect calibration.**

**Breakthrough diagnosis:** The zero leaderboard score is not a modeling failure. Competition weights are concentrated on entity-horizon rows that experienced structural breaks/regime changes between the training cutoff and the evaluation period. For these rows, last known training value is a poor predictor regardless of model sophistication. No historical data approach can predict a structural break because breaks are by definition discontinuous.

</details>

<details>
<summary><strong>Iterations 8–18 — Intermediate Experimentation</strong></summary>

Various experiments including: additional feature engineering variants, alternative ensemble architectures, weight distribution analysis, target encoding experiments. These informed the architecture of Iteration 19 but did not individually produce leaderboard scores.

</details>

<details>
<summary><strong>Iteration 19 — Horizon + Sub_Category Dual Ensemble</strong> <code>CV: 0.336 | Private LB: 0.1889 ✅ First non-zero LB</code></summary>

**What changed:** Synthesized insights from two high-scoring public notebooks plus original innovations:
- Horizon-aware target encoding (sub_code, sub_category) from `ts_index ≤ 3500` only
- Feature spreads (feature_al − feature_am, feature_cg − feature_by)
- Group mean features by (code, sub_code, sub_category, horizon)
- Cross-sectional z-scores for top 15 features (within ts_index)
- Cyclic time features (sin/cos at periods 50, 100, 200)
- 4 horizon-specific models + 5 sub_category-specific models = 9 total
- Power-weighted blending (power=2.5) using validation scores as blend weights
- 2-seed ensemble per model; ts_index removed as raw feature; single val split at ts_index=3500

**First non-zero private leaderboard score: 0.1889.**

</details>

<details>
<summary><strong>Iteration 20 — Full Retrain + Bug Fixes + Adaptive Regularisation</strong> <code>Target: >0.22 Private LB</code></summary>

**What changed (improvements):**
- Horizon-aware target encoding (separate encoding per horizon, not just global)
- Full-data retrain (ts_index 1–3601) using best iteration count from validation run
- Adaptive regularisation per horizon: L2 scales from 0.5 (H=1) to 5.0 (H=25)
- Blend power raised 2.5 → 4.0
- 3 seeds instead of 2

**Bug fixes over Iter19:**
1. `reduce_mem()` called immediately after `read_parquet` (not after feature engineering — too late)
2. `FEATURE_COLS` built from explicit whitelist, not a broken set-membership check
3. Group mean features computed after categorical conversion (not before)
4. Test data receives all the same features as train
5. Val predictions and test predictions collected in the same training loop (not trained twice)
6. Sub_category models use horizon-aware TE
7. Full-data retrain actually implemented (was missing entirely in draft)
8. `.fillna()` applied before `.astype()` in blend score mapping

</details>

---

## Results

| Iteration | Key Change | CV Score | Private LB | Status |
|---|---|:---:|:---:|---|
| 1 | Baseline + GroupKFold | 1.000* | ~0.000 | ❌ Leakage |
| 2 | Walk-forward CV | 0.002 | ~0.000 | ✅ Foundation fixed |
| 3 | Huber loss + entity norm | 0.000† | ~0.000 | ❌ Norm failure |
| 4 | Lag features | 0.422 | ~0.000 | ✅ First honest CV |
| 5 | Z-scored lags | 0.277 | 0.000 | ⚠️ H=1 collapse |
| 6 | Sign-flip pruning | 0.547 | 0.000 | ✅ Best CV |
| 7 | Rule-based + sim LB | 0.000 | 0.000 | 🔬 Structural diagnosis |
| 19 | Dual ensemble blend | 0.336 | **0.1889** | ✅ First non-zero LB |
| 20 | Full retrain + fixes | TBD | **>0.22** 🎯 | 🚀 Final submission |

\* CV=1.000 indicates data leakage — not a real score  
† Entity normalisation scale mismatch caused CV to clip to exactly 0.000

---

## Setup & Usage

### Prerequisites

```bash
python >= 3.10
```

### Installation

```bash
git clone https://github.com/your-username/hf-tsf-kaggle.git
cd hf-tsf-kaggle
pip install -r requirements.txt
```

### Data

Data files are **not included** in this repository (competition data, file sizes prohibitive for git).

1. Go to the Kaggle competition page and accept the rules
2. Download `train.parquet` and `test.parquet`
3. Place them in a `data/` folder at the repository root:

```
hf-tsf-kaggle/
└── data/
    ├── train.parquet
    └── test.parquet
```

4. Update `DATA_DIR` in each notebook if your path differs from `/kaggle/input/competitions/ts-forecasting/`

### Running Notebooks

Notebooks are designed to run on **Kaggle CPU kernels** (16GB RAM, no GPU required, no internet access needed after data download). They can also be run locally if you have sufficient RAM (≥16GB recommended for Iter19/20).

```bash
jupyter notebook notebooks/
```

Run in order if you want to follow the progression, or jump directly to any milestone notebook — each is self-contained.

---

## Technical Stack

| Component | Tool | Version | Notes |
|---|---|---|---|
| Language | Python | 3.12 | |
| ML Framework | LightGBM | 4.x | Primary model; Huber loss for fat tails |
| Data Processing | pandas | 2.x | Parquet I/O, feature engineering |
| Numerics | NumPy | 1.26+ | Array operations, metric computation |
| Serialisation | pyarrow | 14.x | Parquet read/write |
| ML Utilities | scikit-learn | 1.4+ | Preprocessing utilities |
| Environment | Kaggle Kernel | CPU | 16GB RAM, Python 3.12 Docker image |
| Report | LaTeX (spconf) | — | IEEE two-column format |

---

## Lessons Learned

These are transferable to any competitive time series forecasting problem:

**On validation:**
- Walk-forward CV is not optional for time series — it's the only valid approach
- CV = 1.0 is a bug report, not a success signal
- Build a simulated leaderboard using late training data; calibrate it against your actual LB before trusting CV scores

**On features:**
- Compute temporal stability of features before including them — features whose correlations flip sign across time periods are anti-signals during inference
- Global autocorrelation can mask strong per-entity structure; always check within groups
- Target encoding must be computed from a fixed historical window, never from the full training set

**On modeling:**
- When the best model is a lookup table, the problem is structural, not technical
- Magnitude calibration matters as much as direction when the metric denominator is `Σwy²`
- Huber loss is appropriate for financial targets with kurtosis >> 10

**On competition strategy:**
- Weight distribution analysis should be one of the first steps — understanding which rows drive the metric determines everything else
- A non-zero simulated LB score is a necessary (not sufficient) condition before trusting any architectural improvement

---

## Citation

If you find this work useful, please cite:

```bibtex
@misc{hf-tsf-kaggle-2026,
  title  = {Hedge Fund Time Series Forecasting: A Diagnostic Approach},
  author = {[Your Name]},
  year   = {2026},
  note   = {Kaggle Competition Submission + IIT Guwahati Term Project},
  url    = {https://github.com/your-username/hf-tsf-kaggle}
}
```

---

## License

This repository is shared for educational purposes. The competition data (`train.parquet`, `test.parquet`) is subject to Kaggle's competition rules and is not redistributed here.

---

<div align="center">

*Built with curiosity, debugged with diagnostics.*

**IIT Guwahati · B.Sc. (Hons) Data Science and Artificial Intelligence · 2026**

</div>
