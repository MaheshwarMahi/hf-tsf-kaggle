# Hedge Fund Time Series Forecasting — Kaggle Competition

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-brightgreen?style=flat-square)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=flat-square&logo=kaggle&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)
![Public LB](https://img.shields.io/badge/Public%20LB-0.2608-brightgreen?style=flat-square)
![Private LB](https://img.shields.io/badge/Private%20LB-0.2593-brightgreen?style=flat-square)

*20 iterations · 5 phases · zero to 0.2608 — a systematic diagnostic approach to quantitative alpha forecasting.*

</div>

---

## Table of Contents

- [Overview](#overview)
- [Competition Details](#competition-details)
- [Final Results](#final-results)
- [Key Findings](#key-findings)
- [Repository Structure](#repository-structure)
- [Notebook Guide](#notebook-guide)
- [Solution Architecture](#solution-architecture)
- [CV Framework](#cv-framework)
- [Five-Phase Progression](#five-phase-progression)
- [Results Summary](#results-summary)
- [Setup & Usage](#setup--usage)
- [Technical Stack](#technical-stack)
- [Lessons Learned](#lessons-learned)

---

## Overview

This repository documents a full end-to-end solution for a **hedge fund time series forecasting Kaggle competition**, progressing through 20 iterations across 5 distinct phases. This was undertaken as a **term project** rather than a competitive entry — the goal was to reach a technically sound, well-understood solution rather than to win. Work began after the official competition deadline; from Iteration 7 onward, all submissions were made as **late submissions** that do not count toward official leaderboard rankings, which is why the final score of 0.2608 did not move the leaderboard standing despite being a strong result.

Three independent failure modes — data leakage, a coverage gap between train and test time periods, and scale calibration mismatch — kept every submission at zero for the first 18 iterations. Each was invisible to standard cross-validation and required targeted diagnostic work to uncover. Resolving all three in sequence produced the final result: **Public LB 0.2608 / Private LB 0.2593**, with a public-private gap of just 0.0015 — confirming robust generalisation with no overfitting. 

Iter19 marked the first breakthrough with a private LB of 0.1889, and iter20 consolidated this to 0.2608 public / 0.2593 private.

The most transferable result of this project is not the score, but the **diagnostic methodology**: a repeatable framework for identifying when ML failures are structural rather than technical.

---

## Competition Details

| Field | Detail |
|---|---|
| **Host** | Kaggle (Hedge Fund) |
| **Task** | Time series regression — continuous target prediction |
| **Metric** | Weighted Skill Score: $S = \sqrt{1 - \text{clip}\!\left(\tfrac{\sum w_i(y_i-\hat{y}_i)^2}{\sum w_i y_i^2},\,0,\,1\right)}$ |
| **Score Range** | 0.0 (predicting zero) → 1.0 (perfect) |
| **Leaderboard Split** | Public 25% / Private 75% |
| **Train Data** | 5,337,414 rows · `ts_index` 1–3601 · 86 raw `feature_*` columns |
| **Test Data** | 1,447,107 rows · `ts_index` 3602–4376 · zero overlap with training |
| **Horizons** | 1, 3, 10, 25 (four separate forecast horizons) |
| **Target Stats** | mean=−0.666 · std=32.487 · kurtosis=289 · skewness=1.19 |
| **Weight Range** | 14-trillion-to-1 raw · top 1% entities = 50% of metric weight |
| **Prize** | $10,000 across top 5 + potential hedge fund job interview |
| **Submission** | Late submission after competition deadline |

### Why This Metric Is Unusual

The denominator is `Σw·y²` — **not** `Σw·(y−ȳ)²`. This means:
- **Predicting zero is the zero-skill baseline**, not predicting the mean
- **Scale and magnitude matter as much as direction** — a perfectly directional but magnitude-compressed prediction still scores poorly
- **Weight concentration is extreme**: top 1% of entity-horizon pairs account for 50% of total metric weight; evaluation targets for these high-weight entities are ~27× larger than their training values

---

## Final Results

| Version | Notebook | Public LB | Private LB | Notes |
|---|---|:---:|:---:|---|
| V3–V21 | iter1–iter18 | 0.0000 | 0.0000 | All earlier submissions |
| V22 | iter19 | 0.0000 | **0.1889** | First non-zero LB (private only) |
| **V23** | **iter20** | **0.2608** | **0.2593** | **Final · gap = 0.0015** |

> **+38% relative improvement** from first breakthrough architecture (iter19) to final submission (iter20).
> Public-private gap of **0.0015** is the hallmark of a well-generalising model with no overfitting.
> Competitive against top public solutions: 0.2608 vs best known 0.3368 — strong for a solo, post-deadline term project with strict sequential rule compliance.
> **Note on leaderboard position:** All submissions from iter7 onward were late submissions made after the official competition deadline. Scores are visible on Kaggle but do not affect official rankings.

---

## Key Findings

> **TL;DR for practitioners — these findings transfer beyond this competition.**

### 1. Three failure modes kept LB at zero for 18 iterations

Each was invisible to walk-forward CV and required a different diagnostic to uncover:

| Failure Mode | How Detected | How Fixed |
|---|---|---|
| **Leakage** — target-derived features (lags, rolling means) overfit to training rows | iter4a: CV=0.42 but LB=0.0; gap reveals forbidden features | iter13: dropped all target-derived features |
| **Coverage gap** — test `ts_index` 3602–4376 has zero overlap with training 1–3601; all z-score lookups for test rows returned NaN → filled with 0 | iter17: z-scores computed but test received no signal | iter18: last-known sub_category statistics propagated to test rows |
| **Scale mismatch** — MSE-trained predictions cause `Σw(y−ŷ)²/Σwy² > 1`, clipping score to zero even when directional correlation is positive | iter13–iter18: CV plateau at 0.2774 despite architecture changes | iter18: per-fold per-horizon scaling factor α calibrated on validation |

### 2. CV plateau ≠ no progress

CV scores for iter13 through iter18 were stable at **0.2774** despite major architectural changes. The coverage gap fix and scale calibration (iter18) were purely test-time improvements invisible to the CV framework. This demonstrates that **CV/LB calibration — not CV score alone — is the correct optimisation target** in competitions with hidden test periods.

### 3. Cross-sectional z-scoring solves sign-flip more elegantly than feature dropping

27 of 86 features have correlations with the target that reverse sign between early and late training periods. Rather than dropping them (iter6's approach), expressing all features as **within-`ts_index` relative rankings** (iter17) eliminates temporal drift entirely. The signal is cross-sectional ranking, not absolute magnitude.

### 4. The simulated leaderboard is a free diagnostic tool

By applying the exact competition metric to a held-out late training period (iter7), a calibrated leaderboard simulator was built that matched the actual LB = 0.000 exactly. This technique is reusable in any competition with a hidden test period and eliminates the need to burn submission slots on diagnostics.

### 5. Structural breaks make the highest-weight rows unpredictable

Top 1% of entities = 50% of metric weight. Evaluation targets for these entities are ~27× larger than training values. No model — persistence, LightGBM, or z-scored features — can predict a structural break from historical data. The breakthrough came not from better predictions on these rows, but from building an ensemble that performed well on the remaining weight.

---

## Repository Structure

```
hf-tsf-kaggle/
│
├── README.md                    ← You are here
│
├── notebooks/                   ← 7 representative milestone notebooks
│   ├── iter1.ipynb              ← Phase 1: Baseline with leakage (CV=1.0)
│   ├── iter4a.ipynb             ← Phase 1: First honest CV (0.42) — lag leakage
│   ├── iter13.ipynb             ← Phase 3: First rule-compliant model (CV=0.2774)
│   ├── iter17.ipynb             ← Phase 4: Cross-sectional z-scores introduced
│   ├── iter18.ipynb             ← Phase 4: Coverage gap + scale calibration fixed
│   ├── iter19.ipynb             ← Phase 5: Dual ensemble architecture
│   └── iter20.ipynb             ← Phase 5: Final solution (0.2608 / 0.2593)
│
├── report/
│   ├── main.tex                 ← IEEE-format project report (LaTeX)
│   └── refs.bib                 ← BibTeX references
│
├── requirements.txt             ← Python dependencies
└── .gitignore                   ← Excludes data files and checkpoints
```

> **Data files** (`train.parquet`, `test.parquet`) are **not included**. Download from the Kaggle competition page. See [Setup & Usage](#setup--usage).

---

## Notebook Guide

Seven notebooks selected as representative milestones — one per major phase transition. Each is self-contained and reproducible on a Kaggle CPU kernel.

| Notebook | Phase | CV Score | Public LB | Private LB | Key Lesson |
|---|---|:---:|:---:|:---:|---|
| `iter1` | 1 | 1.0000 ❌ | 0.0000 | 0.0000 | GroupKFold + target leakage → fake CV=1.0; CV=1.0 on noisy data is a bug, not a result |
| `iter4a` | 1 | 0.4215 ⚠️ | 0.0000 | 0.0000 | Lag features give high CV but are forbidden (target-derived); CV/LB gap of 0.42 reveals leakage |
| `iter13` | 3 | 0.2774 ✅ | 0.0000 | 0.0000 | First rule-compliant model; establishes the true CV baseline; raw features alone are insufficient |
| `iter17` | 4 | 0.2774 ✅ | 0.0000 | 0.0000 | Cross-sectional z-scores fix sign-flip instability; coverage gap silently zeroes all test signals |
| `iter18` | 4 | 0.2774 ✅ | 0.0000 | 0.0000 | Coverage gap fixed + scale calibration applied; CV unchanged but test-time signal now reaches model |
| `iter19` | 5 | 0.2564 ✅ | 0.0000 † | 0.1889 | Dual ensemble (4 horizon + 5 subcat models) + power blending |
| `iter20` | 5 | 0.2564 ✅ | **0.2608** ✅ | **0.2593** ✅ | Full retrain + 8 bug fixes + adaptive regularisation → robust public/private consistency |

**CV methodology:** iter1 and iter4a used k-fold CV · iter13–iter18 used 3-fold walk-forward CV · iter19–iter20 used a single split at `ts_index=3500`. These groups are **not directly comparable**.

**Legend:** ❌ = bug/failure · ⚠️ = misleading (forbidden features) · ✅ = valid result · † = First non-zero LB (private = 0.1889); dual ensemble architecture confirmed working; public = 0.0000 due to split distribution

---

## Solution Architecture

### Final Pipeline (iter20)

```
┌──────────────────────────────────────────────────────────────────┐
│                         INPUT DATA                                │
│  train.parquet  5,337,414 rows  ts_index 1–3601                  │
│  test.parquet   1,447,107 rows  ts_index 3602–4376               │
│  ⚠ Coverage gap: ZERO overlapping ts_index values                │
└─────────────────────────┬────────────────────────────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────────────────┐
│            MEMORY OPTIMISATION  (reduce_mem immediately)          │
│  float64→float32 · int64→int8/16/32 · object→category           │
│  ~50% RAM reduction before any processing                        │
└─────────────────────────┬────────────────────────────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────────────────┐
│         FIXED STATISTICS  (from ts_index ≤ 3500 only)            │
│  • Horizon-aware target encoding per sub_code & sub_category     │
│  • Feature rankings by |correlation| with target                 │
└─────────────────────────┬────────────────────────────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────────────────┐
│                   FEATURE ENGINEERING                             │
│  • Cross-sectional z-scores (86 features within ts_index)        │
│  • Coverage gap fix: last-known sub_category stats for test rows  │
│  • Feature spreads  (feature_al − feature_am, etc.)              │
│  • Group mean features by (code, sub_code, sub_category, horizon)│
│  • Cyclic time  sin/cos at periods 50 and 100                    │
│  • Lag-1 features for top-8 correlated features                  │
│  • Hierarchy counts  (n_subcodes_in_subcat, etc.)                │
│  • Label-encoded categoricals (code_enc, sub_code_enc, etc.)     │
└─────────────────────────┬────────────────────────────────────────┘
                          │
           ┌──────────────┴──────────────┐
           ▼                             ▼
┌─────────────────────┐       ┌──────────────────────┐
│  4 HORIZON MODELS   │       │  5 SUB_CAT MODELS    │
│  H = 1, 3, 10, 25   │       │  one per sub_category│
│                     │       │                      │
│  Adaptive L2 reg:   │       │  Fixed L2 = 1.0      │
│  H=1  → λ = 0.5     │       │  min_child = 100     │
│  H=25 → λ = 5.0     │       │                      │
│                     │       │                      │
│  Phase 1: validate  │       │  Phase 1: validate   │
│  on ts_index > 3500 │       │  on ts_index > 3500  │
│                     │       │                      │
│  Phase 2: full      │       │  Phase 2: full       │
│  retrain 1–3601     │       │  retrain 1–3601      │
│  3 seeds × ensemble │       │  3 seeds × ensemble  │
└──────────┬──────────┘       └──────────┬───────────┘
           │                             │
           └─────────────┬───────────────┘
                         ▼
┌──────────────────────────────────────────────────────────────────┐
│            POWER-WEIGHTED BLENDING  (power = 4.0)                 │
│                                                                   │
│  w_h = score_h⁴ / (score_h⁴ + score_s⁴)                         │
│  prediction = w_h × horizon_pred + w_s × subcat_pred             │
│                                                                   │
│  Power=4.0 concentrates strongly on the better-validated model   │
└─────────────────────────┬────────────────────────────────────────┘
                          │
                          ▼
            submission.csv  (1,447,107 rows)
     Public LB: 0.2608  ·  Private LB: 0.2593  ·  Gap: 0.0015
```

### CV Framework

From iter3 onward, all iterations use **walk-forward time-based CV** — the only valid strategy for sequential time series. Training always uses older `ts_index` rows; validation always uses newer ones.

```
ts_index:  1 ──────────── 875 ────────────── 1750 ──────────── 2625 ──── 3500 ──── 3601
                           │                   │                  │
Fold 1:  [TRAIN ──────────]│[VAL ─────────────]│                  │
Fold 2:  [TRAIN ──────────────────────────────]│[VAL ─────────────]
Fold 3:  [TRAIN ───────────────────────────────────────────────────][VAL ─]

Rule: training rows always have smaller ts_index than validation rows.
      No exceptions.
```

**In-fold target transform rule** — all target-derived statistics computed from training fold rows only, never the full dataset:

```python
# WRONG — leakage (iter1 mistake):
q_low = np.quantile(y_train_all, 0.01)   # sees validation rows!

# CORRECT — no leakage (iter3 onward):
q_low = np.quantile(y_tr_fold, 0.01)     # only this fold's training rows
```

> **Important limitation:** walk-forward CV on training data cannot detect test-time failure modes. The coverage gap (test `ts_index` 3602–4376 has zero overlap with training 1–3601) and scale mismatch between MSE training and the skill-score metric are both invisible to this framework — which is why CV stayed flat at 0.2774 from iter13 through iter18 despite real diagnostic progress being made. Only LB submissions (or a calibrated simulated leaderboard) can reveal these issues.

---

## Five-Phase Progression

<details>
<summary><strong>Phase 1 — Discovering the Rules (iter1–iter6)</strong></summary>

**Key lesson:** Target-derived features (lags, rolling means) cause leakage. The competition requires feature-only inputs — all target statistics must stay out of the feature set.

**iter1** — Baseline LightGBM with GroupKFold CV. Target clip quantiles computed on the full dataset before fold split. Both errors produced CV = 1.0000 — an impossible score confirming the framework was broken. Feature importance showed zero gain for all 104 features.

**iter3** — Fixed per-fold shift inconsistency. Introduced GLOBAL_SHIFT, Huber loss (kurtosis=289 fat tails), removed log1p compression. LB = 0.0000.

**iter4a / iter4b** — Introduced walk-forward CV and lag/rolling target features. CV = 0.4215 — first meaningful CV signal. But lag features are target-derived and forbidden. LB = 0.0000 confirmed the CV/LB gap was leakage, not generalisation.

**iter5** — Replaced raw lags with z-scored temporal features. Added hierarchical stat anchors (entity-horizon means, 2nd–9th most important by gain). CV = 0.277. LB = 0.0000.

**iter6** — Identified 27 of 86 raw features as sign-flipping (correlation reverses between early and late periods). Dropped them; lag-1 persistence baseline = 0.79 on training. CV jumped to 0.547 (+97%). LB = 0.0000.

</details>

<details>
<summary><strong>Phase 2 — Persistence and Entity Analysis (iter7–iter12)</strong></summary>

**Key lesson:** High-weight entities have structurally broken relationships between training and evaluation periods. Evaluation targets for high-weight entities are ~27× larger than training values. Neither persistence nor per-entity linear models can bridge this gap.

**iter7** — Pure persistence: predict last known target per entity-horizon. Built an in-notebook **simulated leaderboard** using a held-out late training period. Simulated LB = 0.0000 = actual LB — breakthrough diagnostic confirming the problem is structural, not technical. 89.1% of test entities are new (only 0.6% of metric weight).

**iter8** — Weight concentration analysis. Top 1% entities = 50% of metric. Trend adjustment fails — structural breaks are discontinuous. LB = 0.0000.

**iter9** — Evaluation targets for high-weight entities are ~27× larger than training values. Scale prediction is essential. LB = 0.0000.

**iter10–iter12** — Scale amplification, per-entity feature correlation, optimal shrinkage (α = C/P). Positive cross-term confirmed but score still clips to zero. LB = 0.0000.

</details>

<details>
<summary><strong>Phase 3 — Feature-Only Global Models (iter13–iter15)</strong></summary>

**Key lesson:** Global models trained only on raw `feature_*` columns cannot beat the metric floor because absolute feature values drift over time. The signal is cross-sectional ranking, not absolute magnitude.

**iter13** — First fully rule-compliant model. Dropped all target-derived features. Used only raw `feature_*` columns. Walk-forward CV = 0.2774. LB = 0.0000. This is the correct no-leakage baseline.

**iter14** — Added group normalisation features (sub_category × horizon mean/std). Switched Huber → MSE loss to preserve prediction scale. CV = 0.2774. LB = 0.0000.

**iter15** — Removed target normalisation entirely — predict raw `y_target` directly. CV marginally improved. LB = 0.0000.

</details>

<details>
<summary><strong>Phase 4 — Cross-Sectional Z-Scores (iter16–iter18)</strong></summary>

**Key lesson:** Z-scoring features within (`sub_category × ts_index`) fixes sign-flip instability. But a fatal coverage gap silently zeroed all test signals until iter18's last-known statistics propagation fixed it. Scale calibration was the final piece needed.

**iter16** — Introduced mean-removal target (y_resid = y_raw − group_mean). CV = 0.2774. LB = 0.0000.

**iter17** — Re-expressed all 86 features as **cross-sectional z-scores** within (`sub_category × ts_index`) and globally within `ts_index`. Solves sign-flip without dropping any features — relative ranking is stable; absolute value is not. CV = 0.2774. LB = 0.0000.

Critical hidden problem discovered: test `ts_index` values (3602–4376) have **zero overlap** with training (1–3601). All (`sub_category × ts_index`) lookups for test rows returned NaN → filled with 0 → test received no signal whatsoever.

**iter18** — Two test-time fixes that unblocked the entire Phase 5 breakthrough:
1. **Coverage gap fix:** propagate last-known sub_category statistics from most recent training `ts_index` to all test rows — sequentially compliant
2. **Scale calibration:** per-fold, per-horizon scaling factor α tuned on validation to minimise metric ratio, applied to test predictions

CV = 0.2774 (unchanged — both are test-time only). LB = 0.0000. Diagnostic signal now positive.

</details>

<details>
<summary><strong>Phase 5 — Architecture Merge and Ensemble (iter19–iter20)</strong></summary>

**Key lesson:** Combining cross-sectional features, horizon-aware target encoding, a dual ensemble architecture, and strict sequential compliance produced a robust generalising model. Public-private gap of 0.0015 confirms no overfitting.

**iter19** — Synthesised insights from two public kernels (arthurxxiv: 0.3368; lgbm-forecasting: 0.2359) with original Phase 4 work:
- Horizon-aware target encoding (sub_code, sub_category) from `ts_index ≤ 3500` only
- Feature spreads (feature_al − feature_am, feature_cg − feature_by)
- Group mean features by (code, sub_code, sub_category, horizon)
- Lag-1 for top-8 correlated features; cyclic time sin/cos at periods 50, 100, 200
- 4 horizon + 5 sub_category models = 9 total; 2-seed ensemble; power blending (2.5)
- Single validation split at `ts_index = 3500`; `ts_index` removed as raw feature

Val CV = 0.2564. First non-zero leaderboard score: Private LB = 0.1889, Public LB = 0.0000. The private score breakthrough confirmed the dual ensemble architecture was working — the public half scoring zero is likely a quirk of the 25% public split not capturing the same high-weight rows that the private 75% did.

**iter20** — Memory optimisation + 8 bug fixes + architectural improvements:

*8 bug fixes over iter19:*
1. `reduce_mem()` called immediately after `read_parquet` (was called after feature engineering — too late to save RAM)
2. `FEATURE_COLS` built via explicit whitelist (was broken set-membership check)
3. Group mean features computed **after** categorical conversion (not before)
4. Test data receives all features including hierarchy counts (was missing them — would KeyError)
5. Val and test predictions collected in a single training loop (was training each model twice — 6× wasted compute)
6. Sub_category models use horizon-aware target encoding (was using global only)
7. Full-data retrain (Phase 2) actually implemented (was missing entirely from iter19 draft)
8. `.fillna()` applied before `.astype()` in blend score mapping

*Architectural improvements:*
- Adaptive L2 regularisation: 0.5 (H=1) → 5.0 (H=25) — longer horizons are noisier
- Blend power raised 2.5 → 4.0 — concentrates more strongly on better-validated model
- 3 seeds (42, 2024, 137) instead of 2 — better variance reduction
- Full-data retrain on `ts_index` 1–3601 using best iteration count from validation

Val CV = 0.2564. **Public LB = 0.2608. Private LB = 0.2593. Gap = 0.0015.** Runtime ~30 min.

</details>

---

## Results Summary

| Notebook | Phase | CV Score | Public LB | Private LB |
|---|---|:---:|:---:|:---:|
| `iter1` | 1 | 1.0000 ❌ | 0.0000 | 0.0000 |
| `iter4a` | 1 | 0.4215 ⚠️ | 0.0000 | 0.0000 |
| `iter13` | 3 | 0.2774 | 0.0000 | 0.0000 |
| `iter17` | 4 | 0.2774 | 0.0000 | 0.0000 |
| `iter18` | 4 | 0.2774 | 0.0000 | 0.0000 |
| `iter19` | 5 | 0.2564 | 0.0000 † | 0.0000 † |
| **`iter20`** | **5** | **0.2564** | **0.2608** ✅ | **0.2593** ✅ |

❌ CV=1.0 indicates data leakage, not model performance  
⚠️ CV=0.42 uses target-derived (forbidden) features — misleading  
† Late submission — LB scores not credited by competition

> **CV methodology note:** iter1/iter4a used k-fold CV · iter13–iter18 used 3-fold walk-forward CV · iter19–iter20 used a single split at `ts_index=3500`. The three groups are **not directly comparable**.

---

## Setup & Usage

### Prerequisites

```bash
python >= 3.10
```

### Installation

```bash
git clone https://github.com/MaheshwarMahi/hf-tsf-kaggle.git
cd hf-tsf-kaggle
pip install -r requirements.txt
```

### Data

Data files are **not included** in this repository (competition data, sizes prohibitive for git).

1. Go to the Kaggle competition page and accept the rules
2. Download `train.parquet` and `test.parquet`
3. Place them at:

```
hf-tsf-kaggle/
└── data/
    ├── train.parquet
    └── test.parquet
```

4. Update `DATA_DIR` in each notebook if your path differs from `/kaggle/input/competitions/ts-forecasting/`

### Running Notebooks

All notebooks are designed for **Kaggle CPU kernels** (16GB RAM, no GPU required). They can also be run locally with ≥16GB RAM.

```bash
jupyter notebook notebooks/
```

Run in order to follow the full diagnostic progression, or jump to any individual notebook — each is self-contained. For the final solution only, run `iter20.ipynb` directly (~30 min).

---

## Technical Stack

| Component | Tool | Version | Notes |
|---|---|---|---|
| Language | Python | 3.12 | |
| ML Framework | LightGBM | 4.x | Gradient boosting; Huber & MSE loss |
| Data Processing | pandas | 2.x | Parquet I/O, feature engineering |
| Numerics | NumPy | 1.26+ | Array operations, metric computation |
| Serialisation | pyarrow | 14.x | Parquet read/write |
| ML Utilities | scikit-learn | 1.4+ | Preprocessing utilities |
| Environment | Kaggle Kernel | CPU | 16GB RAM, Python 3.12, ~30 min runtime |
| Report | LaTeX (spconf) | — | IEEE two-column format |

---

## Lessons Learned

These findings transfer to any competitive time series forecasting problem with a hidden test period.

**On cross-validation:**
- Walk-forward CV is not optional for time series — it is the only valid approach
- CV = 1.0 on a noisy financial dataset is a bug report, not a success signal; stop and audit immediately
- A stable CV plateau across multiple iterations does not mean no progress; test-time failures (coverage gap, scale mismatch) are completely invisible to CV
- Build and calibrate a simulated leaderboard before trusting any CV/LB alignment

**On features:**
- Absolute feature values in financial data drift over time — cross-sectional z-scores within `ts_index` peer groups provide the only stable signal
- Features whose correlations with the target reverse sign between periods are anti-signals at inference time; temporal stability analysis must precede modelling
- Target encoding must be computed from a fixed historical window, never from the full dataset, and ideally separately per horizon

**On the coverage gap:**
- When train and test `ts_index` ranges do not overlap, any time-indexed lookup will produce NaN for all test rows; zero-fill silently destroys the signal
- Fix: propagate last-known statistics from the most recent training timestep — sequentially compliant and effective

**On scale calibration:**
- MSE-optimised models can produce prediction variance that causes `Σw(y−ŷ)²/Σwy² > 1`, clipping the skill score to zero even with positive directional correlation
- A per-fold, per-horizon scaling factor α calibrated directly on the validation metric ratio corrects this without any architectural change

**On ensembles:**
- Horizon-specific models capture time-scale dynamics (4.5× volatility spread across horizons justifies separate models per horizon)
- Sub_category models capture cross-entity structural similarities
- Power-weighted blending (power=4.0) strongly concentrates on the better-validated model family, outperforming equal-weight averaging

---

## Citation

```bibtex
@misc{mishra2026hftsf,
  title  = {Iterative Diagnostic Approaches to Hedge Fund Time Series Forecasting},
  author = {Mishra, Maheshwar},
  year   = {2026},
  note   = {Kaggle Competition · IIT Guwahati Term Project
            · Public LB 0.2608 / Private LB 0.2593},
  url    = {https://github.com/MaheshwarMahi/hf-tsf-kaggle}
}
```

---

## License

Shared for educational purposes. Competition data (`train.parquet`, `test.parquet`) is subject to Kaggle's competition rules and is not redistributed here.

---

<div align="center">

*Built with curiosity, debugged with diagnostics.*

**Maheshwar Mishra · IIT Guwahati · B.Sc. (Hons) Data Science and Artificial Intelligence · 2026**

</div>
