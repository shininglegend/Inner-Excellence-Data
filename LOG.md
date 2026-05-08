# Data editing and cleaning log

1. Renamed files to have substack files start with `S_` and convertkit with `CK_`
2. Merged ConvertKit into Substack → `merged_S_CK.csv` (see `merge_S_CK.py`).
   - Base: `S_subscriber-export-2026-04-01-15-31-57.csv` (10,749 rows, one row per email).
   - Left-joined `S_email_list.innerexcellence.csv` on lowercased email → `sel_*` columns (10,742 matched, 7 missing).
   - Left-joined `CK_sub_export.csv` on lowercased email → `ck_*` columns (10,207 matched, 542 Substack emails had no CK match).
   - Dropped 809 CK emails not present in Substack (per instruction).
   - Verified `CK_sub_export.csv` and `CK_accounts_created.csv` are row-for-row identical, so only one was used.
   - Output: 10,749 rows × 63 columns.
3. Cleaned `merged_S_CK.csv` → `cleaned_S_CK.csv` (see `clean_merged.py`), the analysis-ready version.
   - Canonical `signup_date` + `signup_source`: use `ck_created_at` when it's strictly more than 1 day earlier than Substack `Start date`; otherwise use `Start date`. Final counts: 10,192 `convertkit`, 557 `substack`.
   - Canonical `country` and `state`: coalesced with CK preference. For the 51 rows where CK and Substack disagreed (5 country, 46 state), **Substack was taken as source of truth** per decision during the run (most of the "state" disagreements were format differences — CK full name vs. Substack 2-letter abbreviation — and Substack's abbrev form was kept for consistency).
   - Dropped columns (all preserved in `merged_S_CK.csv` for audit): `Start date`, `Country`, `State/Province`, `ck_created_at`, `ck_status`, `ck_city`, `ck_country`, `ck_state`, `sel_created_at`, `sel_expiry`, `sel_first_payment_at`.
   - `Name` and `ck_first_name` kept side-by-side (different info: full vs first).
   - Output: 10,749 rows × 56 columns.
4. Dropped a few cols:
    `Email`,
    `ck_utm_content`,
    `ck_utm_term`,
    `ck_utm_source`,
    `ck_utm_medium`,
    `ck_utm_campaign`,
5. Refreshed Substack base on 2026-05-05 → `cleaned_S_CK_v3.csv` (analysis-ready, 10,911 rows × 50 cols).
   - New base: `S_subscriber-export-2026-05-05-23-48-16.csv` (10,911 rows). Auxiliary files (`CK_sub_export.csv`, `S_email_list.innerexcellence.csv`) and post data unchanged.
   - vs. previous base: 195 new emails, 33 emails dropped (in old export, removed by Substack — 32 free, 1 paid). 10,716 overlap.
   - `merge_S_CK.py` updated to point at the new base; output renamed to `merged_S_CK_v3.csv` (63 cols).
   - `clean_merged.py` updated: source/output → v3 paths; conflict resolution hardcoded to **Substack wins** (was interactive in step 3); column drops from step 4 (`Email` + 5 `ck_utm_*`) folded into the `DROP` set so the cleaning step now produces the 50-col analysis schema directly.
   - Final counts: 10,160 `convertkit`, 751 `substack`. Country conflicts: 4. State conflicts: 46. (All resolved Substack-wins.)
   - `cleaned_S_CK.csv`, `cleaned_S_CK_v2.csv`, `merged_S_CK.csv` left on disk as audit artifacts; no longer reproducible from the current scripts.
6. Built ML model to predict free → paid upgrades (see `ML_PLAN.md`, `predict_paid.ipynb`, `predict_paid_lib.py`, `score_free_users.py`).
   - Target: `is_paid = (Revenue > 0)` — 98 positives, 0.9% prevalence. Reuses EDA definition.
   - Two models trained side-by-side: a "lookalike" model (full feature set, leak-prone) and a strict no-leak model (signup-time + pre-conversion engagement reconstructed from `S_posts/<id>.delivers.csv` and `.opens.csv`).
   - Pre-conversion features use only window-invariant ratios (`pre_open_rate` = unique posts opened / delivered in pre-conversion window). Raw counts and `pre_window_days` were dropped because paid users had median 7.6d windows vs free 92d → they leak the conversion event itself.
   - 5-fold CV results: strict GBM PR-AUC 0.31, P@50 = 20% (~22× lift). Matches lookalike GBM, confirming most predictive signal lives in clean pre-conversion engagement.
   - Outputs: `free_user_propensity_ranked.csv` (10,811 free subs ranked), `propensity_report.png` (PR/ROC/calibration), `shap_summary.png`. Added `scikit-learn`, `shap` to `pyproject.toml`. Added `S_posts/README.md` documenting the per-post event data.
   - `score_free_users.py` upgraded to compute OOF predictions via 5-fold CV and emit empirical metrics: `expected_hit_rate` (= "of users scoring ≥ this one in OOF, what % were paid") and `expected_lift` (vs 0.9% base rate). Also added display-only `posts_delivered` and `posts_opened` columns so the CSV is self-explaining — readers can spot scores driven by signup-time features alone (`posts_delivered = 0`) and filter to engagement-backed scores. Top-10 hit rate ≈ 41% (46× lift); top-50 ≈ 39% (43× lift).