"""Score currently-free subscribers by paid-conversion propensity.

Runs 5-fold CV over the strict no-leak GBM to get out-of-fold (OOF) predictions
for every subscriber. From those OOF scores + true labels, we build a
precision-at-rank lookup curve that maps any score to its **empirical** hit rate
("of users at or above this score, what % were paid?"). For each currently-Free
subscriber, the output includes:

  propensity         — raw GBM score, useful only for ranking
  expected_hit_rate  — historical % paid among users scoring >= this user
  expected_lift      — expected_hit_rate / 0.9% base rate
  posts_delivered    — unique posts delivered to them in their pre-conversion window
  posts_opened       — unique posts they opened (subset of delivered)
  pre_open_rate      — opened / delivered (the model's strongest signal)

See ML_PLAN.md for context and predict_paid.ipynb for the full evaluation.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from predict_paid_lib import (
    RNG,
    build_feature_matrix,
    build_target,
    compute_pre_conversion_features,
    load_data,
    load_post_events,
    make_pipeline,
)

OUT_PATH = "free_user_propensity_ranked.csv"


def main():
    # Load subscriber data + per-post delivers/opens event logs.
    df = load_data()
    y = build_target(df)  # is_paid = (Revenue > 0); 98 positives in 10,911
    post_events = load_post_events()
    base_rate = y.mean()

    # Strict-mode features = signup-time fields + window-invariant pre-conversion
    # engagement (pre_open_rate, pre_had_delivery). No leak-prone counters.
    X = build_feature_matrix(df, "strict", post_events=post_events)

    # 5-fold CV → out-of-fold predictions. Each user is scored by a model that
    # did NOT see them during training, so the resulting score curve is honest.
    # We use these OOF scores BOTH for ranking free users AND for building the
    # precision lookup — keeping the two consistent.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        pipe = make_pipeline("gbm", X)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]

    # Precision-at-rank lookup. Sort all 10,911 OOF scores descending, then for
    # each rank K compute (cumulative paid users in top K) / K. This is the
    # empirical hit rate of any campaign targeting the top-K cohort.
    sort_desc = np.argsort(-oof)
    sorted_scores_desc = oof[sort_desc]
    sorted_y_desc = y.values[sort_desc]
    cum_paid_at_rank = np.cumsum(sorted_y_desc) / np.arange(1, len(y) + 1)

    # Pull raw delivery/open counts (display-only; NOT in the model — they leak
    # via window-length asymmetry between paid and free users).
    pre_full = compute_pre_conversion_features(df, post_events[0], post_events[1])
    pre_full.index = df.index

    # Keep only currently-Free subscribers (the targetable population).
    is_free = df["Type"].fillna("").str.strip().eq("Free")
    out = pd.DataFrame({
        "email": df.loc[is_free, "email"].values,
        "signup_date": df.loc[is_free, "signup_date"].dt.date.values,
        "country": df.loc[is_free, "country"].values,
        "ck_tags": df.loc[is_free, "ck_tags"].values,
        "propensity": oof[is_free.values],
        "posts_delivered": pre_full.loc[is_free, "pre_deliver_nposts"].astype(int).values,
        "posts_opened": pre_full.loc[is_free, "pre_open_nposts"].astype(int).values,
        "pre_open_rate": X.loc[is_free, "pre_open_rate"].values.round(3),
    }).sort_values("propensity", ascending=False).reset_index(drop=True)

    # Map each free user's score to their rank in the FULL OOF order, then look
    # up cumulative precision at that rank. searchsorted on the ascending-sorted
    # array gives us "how many full-sample users have score >= this user's score".
    asc_scores = sorted_scores_desc[::-1]
    pos_asc = np.searchsorted(asc_scores, out["propensity"].values, side="left")
    rank_in_full = np.clip(len(asc_scores) - pos_asc, 1, len(asc_scores))
    out["expected_hit_rate"] = cum_paid_at_rank[rank_in_full - 1].round(4)
    out["expected_lift"] = (out["expected_hit_rate"] / base_rate).round(2)

    # Decile bucketing on -propensity so decile 1 = top 10%. duplicates="drop"
    # because many users have identical low scores (no engagement, no delivery).
    out["decile"] = pd.qcut(-out["propensity"], 10, labels=False, duplicates="drop") + 1

    # Final column order — propensity first as the model's score, then the
    # interpretable empirical metrics, then the raw inputs that drove the score.
    out = out[[
        "email", "signup_date", "country", "ck_tags",
        "propensity", "expected_hit_rate", "expected_lift",
        "posts_delivered", "posts_opened", "pre_open_rate",
        "decile",
    ]]
    out.to_csv(OUT_PATH, index=False)

    print(f"Wrote {OUT_PATH}: {len(out):,} free subscribers ranked.")
    print(f"Base rate (paid prevalence in full sample): {base_rate:.4%}")
    print()
    print("Top 10 by propensity:")
    print(out.head(10)[[
        "email", "propensity", "expected_hit_rate", "expected_lift",
        "posts_delivered", "posts_opened", "pre_open_rate",
    ]].to_string(index=False))
    print()
    print("Hit rate at common cohort sizes (decision-relevant view):")
    for k in (10, 50, 100, 250, 500, 1000):
        if k <= len(out):
            hit = out["expected_hit_rate"].iloc[k - 1]
            print(f"  top-{k:5d}:  expected hit rate = {hit:.2%}   ({hit / base_rate:.1f}× lift)")


if __name__ == "__main__":
    main()
