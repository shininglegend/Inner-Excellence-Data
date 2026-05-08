# ML Plan — Predicting Free → Paid Upgrades

## Goal

Score the ~10,800 free subscribers in `cleaned_S_CK_v3.csv` by upgrade likelihood, for outreach prioritization. Class project deliverable for BUS 302 - Data.

## Target

`is_paid = (Revenue > 0)` — 98 positives / 10,911 rows = 0.90% prevalence. Same definition used in `eda.ipynb` section 3 and validated against `First paid date` (98 non-null, perfectly overlapping). Includes 4 currently-Free users with non-zero historical revenue (lapsed paid).

## Two models, side by side

| Model | Features | Why |
| --- | --- | --- |
| **A. Lookalike** | All cumulative engagement counters from `cleaned_S_CK_v3.csv` (opens, post views, comments, shares, recency) + signup-time fields + `ck_tags` | Strong but contaminated: counters include post-conversion behaviour for already-paid users. Frame as "who looks most like our paid subscribers right now," not "who will convert." |
| **B. Strict no-leak** | Signup-time fields + `ck_tags` + **pre-conversion engagement** reconstructed from `S_posts/<id>.delivers.csv` and `.opens.csv` | Honest. Per-user events filtered to `timestamp < First paid date` (paid) or `< 2026-05-05` (free). |

The gap (or lack thereof) between A and B *is* the leakage tax — and the headline finding for the writeup.

## Hard leakage drops (both models)

```
LEAK_COLS = [
    "Stripe plan", "Cancel date", "Paid upgrade date",
    "First paid date", "Revenue", "Subscription source (paid)",
    "Expiration date", "Type", "sel_plan",
    "sel_active_subscription", "Sections",
]
PII_COLS = ["email", "Name", "ck_first_name"]
```

## Pre-conversion features (Model B)

Per-user, computed from `S_posts/*.delivers.csv` + `*.opens.csv`:

- Window: `[max(signup_date, 2026-02-02), First paid date or 2026-05-05)`.
- **`pre_open_rate`** = unique posts opened in window / unique posts delivered in window. Ratio is invariant to window length → no leak.
- **`pre_had_delivery`** = binary, did they receive any post in window? (Distinguishes "0 because brand new" from "0 because disengaged".)

**Discarded** because they leak (paid window median 7.6d vs free 92d): raw counts, `pre_window_days`, `pre_opens_per_day`. See `S_posts/README.md`.

## Feature engineering (both models)

- **Static / signup-time:** `tenure_days`, `signup_source`, `Subscription source (free)`, `Bestseller`, `sel_email_disabled`.
- **High-cardinality categoricals → frequency-encode:** `country` (bucket <50), `state` (bucket <20), `ck_referrer` (extract domain, bucket <5).
- **`ck_tags` (multi-label) → MultiLabelBinarizer:** keep tags ≥30 rows, plus `n_tags` count.
- **Lookalike-only:** raw 6mo/30d/7d engagement counters, engineered rates (`open_rate_6mo`, `click_rate`, `post_density_6mo`), recency (`days_since_last_open`, `days_since_last_click`).

## Modeling

For each feature set, train both:

| Algo | Class |
| --- | --- |
| Logistic regression baseline | `LogisticRegression(class_weight="balanced", max_iter=2000)` + `StandardScaler` (numeric) + `OneHotEncoder` (low-card cats) via `ColumnTransformer` |
| Gradient-boosted trees (main) | `HistGradientBoostingClassifier(class_weight="balanced", max_iter=500, early_stopping=True)` — handles NaN natively |

- **CV:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` → ~19 positives / fold.
- **No SMOTE.** With 98 positives, synthetic minorities mostly memorize. `class_weight` is sufficient.
- **Metrics:** PR-AUC primary (`average_precision_score`), ROC-AUC secondary, Precision@K for K ∈ {50, 100, 250}, calibration curve.

## Current results (5-fold CV, mean ± std)

From `_predict_paid_dev.py` end-to-end run:

| Model | PR-AUC | ROC-AUC | P@50 | P@100 | P@250 |
| --- | --- | --- | --- | --- | --- |
| Lookalike / logreg | 0.215 ± 0.063 | 0.913 ± 0.034 | 0.184 | 0.126 | 0.066 |
| **Lookalike / GBM** | **0.311 ± 0.091** | 0.885 ± 0.087 | **0.216** | 0.138 | 0.070 |
| Strict / logreg | 0.118 ± 0.071 | 0.815 ± 0.081 | 0.104 | 0.086 | 0.050 |
| **Strict / GBM** | **0.313 ± 0.098** | 0.866 ± 0.058 | **0.200** | 0.124 | 0.055 |

**Key finding so far:** The strict GBM matches the lookalike GBM at PR-AUC ≈ 0.31. The pre-conversion open rate captures essentially all the predictive signal that the cumulative counters do — meaning we can prioritize free users with a **methodologically clean** model.

P@50 = 0.20 → if we email the top-50 strict-model-ranked free users, ~20% are paid-like (vs 0.9% base rate = **~22× lift**).

## Deliverables

| File | Status | Purpose |
| --- | --- | --- |
| `predict_paid.ipynb` | DONE | Narrative notebook for BUS 302: framing/limitations callout up front, both models, comparison plots, SHAP, conclusions |
| `predict_paid_lib.py` | DONE | Shared feature engineering, pipeline, and CV-eval functions imported by the notebook and the scoring script |
| `score_free_users.py` | DONE | Pipeline script — fits strict GBM on full data, scores `Type == "Free"` rows, writes `free_user_propensity_ranked.csv` |
| `S_posts/README.md` | DONE | Documents per-post data structure used by the strict model |
| `propensity_report.png` | DONE | 3-panel: PR curves (lookalike vs strict), ROC curves, calibration |
| `shap_summary.png` | DONE | SHAP summary for the strict GBM, top-15 features |
| `free_user_propensity_ranked.csv` | DONE | 10,811 free subscribers ranked by propensity. Cols: `email, signup_date, country, ck_tags, propensity, decile` |
| `LOG.md` | DONE | Step 6 logged |
| `CLAUDE.md` | DONE | Pointer to ML artifacts added |

## Progress

- [x] EDA + target validation (98 positives, prevalence 0.9%)
- [x] Feature engineering: static, rates, recency, tags, freq-encode
- [x] Pre-conversion engagement reconstruction from `S_posts/`
- [x] Diagnose + remove window-length leak (paid had 7.6d windows vs free 92d)
- [x] 5-fold CV pipeline for both models × both algos — pipeline validated
- [x] `S_posts/README.md`
- [x] `predict_paid_lib.py` — shared library (extracted from dev script)
- [x] `predict_paid.ipynb` — runs end-to-end, all 11 code cells produce outputs
- [x] `score_free_users.py` — produces ranked CSV
- [x] `propensity_report.png`, `shap_summary.png`
- [x] `LOG.md` + `CLAUDE.md` updates

## Things explicitly NOT in scope

- Time-stamped historical snapshots beyond the post window (we only have 7 posts of events).
- SMOTE / oversampling.
- Hyperparameter tuning beyond defaults + early stopping (98 positives → tuning will overfit).
- Causal / uplift modeling.

## Pitfall to flag prominently in the writeup

The lookalike model **looks impressive but has leakage**: cumulative engagement counters for already-paid users include post-upgrade behaviour. Frame the lookalike score as *"who currently resembles our paid subscribers"*, not *"who will convert"*.

The strict model is the one to actually act on: it uses **only** features observable while a user was still free, and matches the lookalike model's predictive power.
