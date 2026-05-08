"""score_free_users_v2.py — second-round scorer.

Same strict no-leak GBM as v1, but restricted to users who received AT LEAST
ONE post in their pre-conversion window. Users with no deliveries have no
engagement signal — the model can only fall back on signup-time fields, so
their scores cluster at the bottom and dilute the precision-at-rank curve.
v2 trains AND scores on the delivered subset only, producing a tighter
ranking of users we can actually differentiate.

Outputs:
  free_user_propensity_ranked_v2.csv — ranked free subscribers (delivered subset)
  propensity_v2_diagnostics.png      — 3-panel: lift curve, score separation, decile mechanism

See ML_PLAN.md for the design and predict_paid.ipynb for the full evaluation.
"""
import matplotlib.pyplot as plt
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

OUT_PATH = "free_user_propensity_ranked_v2.csv"
PLOT_PATH = "propensity_v2_diagnostics.png"


def main():
    df_full = load_data()
    y_full = build_target(df_full)
    post_events = load_post_events()
    X_full = build_feature_matrix(df_full, "strict", post_events=post_events)

    # Filter to users who got at least one post while free. After this filter
    # pre_had_delivery is constant 1, so we drop it (no variance, no signal).
    has_delivery = X_full["pre_had_delivery"] == 1
    df = df_full.loc[has_delivery].reset_index(drop=True)
    X = X_full.loc[has_delivery].drop(columns=["pre_had_delivery"]).reset_index(drop=True)
    y = y_full.loc[has_delivery].reset_index(drop=True)

    n_dropped = (~has_delivery).sum()
    n_dropped_paid = y_full[~has_delivery].sum()
    print(f"Dropped {n_dropped:,} users with no pre-window delivery "
          f"({n_dropped_paid} paid, {n_dropped - n_dropped_paid} free).")
    print(f"Kept {len(df):,} users  positives = {y.sum()}  prevalence = {y.mean():.4%}")
    print()

    base_rate = y.mean()

    # 5-fold CV → out-of-fold predictions on the delivered subset.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        pipe = make_pipeline("gbm", X)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        oof[te] = pipe.predict_proba(X.iloc[te])[:, 1]

    # Precision-at-rank lookup over the delivered subset.
    sort_desc = np.argsort(-oof)
    sorted_scores_desc = oof[sort_desc]
    sorted_y_desc = y.values[sort_desc]
    cum_paid_at_rank = np.cumsum(sorted_y_desc) / np.arange(1, len(y) + 1)

    # Display-only raw counts (NOT in model — leak via window length).
    pre_full = compute_pre_conversion_features(df, post_events[0], post_events[1])
    pre_full.index = df.index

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

    asc_scores = sorted_scores_desc[::-1]
    pos_asc = np.searchsorted(asc_scores, out["propensity"].values, side="left")
    rank_in_full = np.clip(len(asc_scores) - pos_asc, 1, len(asc_scores))
    out["expected_hit_rate"] = cum_paid_at_rank[rank_in_full - 1].round(4)
    out["expected_lift"] = (out["expected_hit_rate"] / base_rate).round(2)
    out["decile"] = pd.qcut(-out["propensity"], 10, labels=False, duplicates="drop") + 1

    out = out[[
        "email", "signup_date", "country", "ck_tags",
        "propensity", "expected_hit_rate", "expected_lift",
        "posts_delivered", "posts_opened", "pre_open_rate",
        "decile",
    ]]
    out.to_csv(OUT_PATH, index=False)

    print(f"Wrote {OUT_PATH}: {len(out):,} delivered free subscribers ranked.")
    print(f"Base rate (paid prevalence in delivered subset): {base_rate:.4%}")
    print()
    print("Top 10 by propensity:")
    print(out.head(10)[[
        "email", "propensity", "expected_hit_rate", "expected_lift",
        "posts_delivered", "posts_opened", "pre_open_rate",
    ]].to_string(index=False))
    print()
    print("Hit rate at common cohort sizes:")
    for k in (10, 50, 100, 250, 500, 1000):
        if k <= len(out):
            hit = out["expected_hit_rate"].iloc[k - 1]
            print(f"  top-{k:5d}:  expected hit rate = {hit:.2%}   ({hit / base_rate:.1f}× lift)")
    print()

    make_diagnostics_plot(oof, y.values, X["pre_open_rate"].values, base_rate, PLOT_PATH)
    print(f"Wrote {PLOT_PATH}")


def make_diagnostics_plot(scores, labels, open_rates, base_rate, path):
    """Three panels:
    1. Lift curve — cumulative hit rate vs top-K (decision-relevant view).
    2. Score histogram by outcome — shows the model separates paid from free.
    3. Decile breakdown — paid % and mean pre_open_rate per score decile.
       This is the 'mechanism' panel: shows the score is essentially tracking
       how well users open posts."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    # Panel 1: cumulative hit rate at rank K
    order = np.argsort(-scores)
    sorted_y = labels[order]
    cum_hit = np.cumsum(sorted_y) / np.arange(1, len(labels) + 1)
    ks = np.arange(1, len(labels) + 1)
    ax = axes[0]
    ax.plot(ks, cum_hit, color="steelblue", lw=2)
    ax.axhline(base_rate, color="grey", ls="--",
               label=f"base rate = {base_rate:.2%}")
    ax.set_xscale("log")
    ax.set_xlabel("Top-K cohort (ranked by propensity, log scale)")
    ax.set_ylabel("Cumulative hit rate (fraction paid)")
    ax.set_title("Lift curve: hit rate at top-K")
    for k in (50, 100, 250, 500):
        if k <= len(labels):
            ax.scatter([k], [cum_hit[k - 1]], color="firebrick", zorder=5, s=40)
            ax.annotate(
                f"K={k}\n{cum_hit[k - 1]:.1%}  ({cum_hit[k - 1] / base_rate:.1f}×)",
                xy=(k, cum_hit[k - 1]), xytext=(8, 8),
                textcoords="offset points", fontsize=9,
            )
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    # Panel 2: score distribution by outcome
    ax = axes[1]
    bins = np.linspace(scores.min(), scores.max(), 40)
    ax.hist(scores[labels == 0], bins=bins, alpha=0.55,
            label=f"free  (n={(labels == 0).sum():,})",
            color="steelblue", density=True)
    ax.hist(scores[labels == 1], bins=bins, alpha=0.7,
            label=f"paid  (n={(labels == 1).sum()})",
            color="firebrick", density=True)
    ax.set_xlabel("Propensity score (out-of-fold)")
    ax.set_ylabel("Density")
    ax.set_title("Score distribution: paid vs free")
    ax.legend()
    ax.grid(alpha=0.3)

    # Panel 3: decile breakdown
    df_d = pd.DataFrame({"score": scores, "y": labels, "open_rate": open_rates})
    df_d["decile"] = pd.qcut(-df_d["score"], 10, labels=False, duplicates="drop") + 1
    by_decile = df_d.groupby("decile").agg(
        paid_pct=("y", "mean"),
        mean_open_rate=("open_rate", "mean"),
        n=("y", "size"),
    )
    ax = axes[2]
    ax2 = ax.twinx()
    deciles = by_decile.index.values
    bars = ax.bar(deciles, by_decile["paid_pct"] * 100, color="firebrick",
                  alpha=0.65, label="paid %")
    ax2.plot(deciles, by_decile["mean_open_rate"], color="steelblue",
             marker="o", lw=2, label="mean pre_open_rate")
    ax.set_xlabel("Decile (1 = top 10% by score)")
    ax.set_ylabel("Paid prevalence (%)", color="firebrick")
    ax2.set_ylabel("Mean pre_open_rate", color="steelblue")
    ax.set_title("Mechanism: open rate ↑ ⇒ paid % ↑")
    ax.set_xticks(deciles)
    ax.tick_params(axis="y", labelcolor="firebrick")
    ax2.tick_params(axis="y", labelcolor="steelblue")
    ax.grid(alpha=0.3, axis="y")
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, loc="upper right")

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
