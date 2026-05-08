"""Shared modeling library for the paid-conversion predictor.
Imported by predict_paid.ipynb (narrative + plots) and score_free_users.py (pipeline).
See ML_PLAN.md for design and S_posts/README.md for the post-event data."""
import glob
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

RNG = 42
TODAY = pd.Timestamp("2026-05-05", tz="UTC")

LEAK_COLS = [
    "Stripe plan", "Cancel date", "Paid upgrade date",
    "First paid date", "Revenue", "Subscription source (paid)",
    "Expiration date", "Type", "sel_plan",
    "sel_active_subscription", "Sections",
]
PII_COLS = ["email", "Name", "ck_first_name"]


def load_data(path="cleaned_S_CK_v3.csv"):
    df = pd.read_csv(path)
    for col in [
        "signup_date", "Last email open", "Last clicked at",
        "Cancel date", "Paid upgrade date", "First paid date", "Expiration date",
    ]:
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def parse_revenue(s):
    return (
        s.astype(str)
        .str.replace(r"[\$,]", "", regex=True)
        .replace({"nan": "0", "": "0", "None": "0"})
        .astype(float)
    )


def build_target(df):
    return (parse_revenue(df["Revenue"]) > 0).astype(int)


def freq_encode(s, min_count=50, fill="other"):
    counts = s.fillna(fill).value_counts()
    keep = counts[counts >= min_count].index
    bucketed = s.fillna(fill).where(s.fillna(fill).isin(keep), fill)
    return bucketed.map(bucketed.value_counts()).astype(float)


def referrer_domain(s):
    return (
        s.fillna("")
        .str.replace(r"^https?://", "", regex=True)
        .str.split("/").str[0]
        .replace("", np.nan)
    )


def tag_binarize(tags_series, min_count=30):
    split = tags_series.fillna("").str.split(r"[,;]")
    split = split.apply(lambda lst: [t.strip() for t in lst if t.strip()])
    all_tags = pd.Series([t for lst in split for t in lst])
    keep = all_tags.value_counts()
    keep = keep[keep >= min_count].index.tolist()
    out = pd.DataFrame(index=tags_series.index)
    for tag in keep:
        col = "tag__" + (
            tag.lower()
            .replace(" ", "_")
            .replace(":", "")
            .replace(",", "")
            .replace("'", "")
        )
        out[col] = split.apply(lambda lst, t=tag: int(t in lst))
    out["n_tags"] = split.apply(len)
    return out, keep


def days_since(ts_series):
    return (TODAY - ts_series).dt.total_seconds() / 86400.0


def load_post_events():
    """Concatenate per-post delivers + opens. Returns (delivers_df, opens_df) with
    timestamp parsed and email lower-cased."""
    delivers = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("S_posts/*.delivers.csv"))])
    opens = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("S_posts/*.opens.csv"))])
    for d in (delivers, opens):
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
        d["email"] = d["email"].str.lower()
    return delivers, opens


def compute_pre_conversion_features(df, delivers, opens):
    """For each user, compute engagement strictly before their conversion (or snapshot
    if free). Window starts at max(signup_date, first_post_date) so paid users with
    very short pre-conversion windows aren't unfairly penalised — we then divide by
    window length to get rates."""
    first_post = delivers["timestamp"].min()
    email_lower = df["email"].str.lower()
    fpd = df["First paid date"]  # already datetime UTC
    window_start = df["signup_date"].clip(lower=first_post)
    window_end = fpd.where(fpd.notna(), TODAY)

    user_idx = pd.DataFrame({
        "email": email_lower.values,
        "ws": window_start.values,
        "we": window_end.values,
    })

    def aggregate(events, value_col_name):
        m = events.merge(user_idx, on="email", how="inner")
        m["ws"] = pd.to_datetime(m["ws"], utc=True)
        m["we"] = pd.to_datetime(m["we"], utc=True)
        m = m[(m["timestamp"] >= m["ws"]) & (m["timestamp"] < m["we"])]
        agg = m.groupby("email").agg(
            n=("post_id", "size"),
            n_unique=("post_id", "nunique"),
        ).rename(columns={"n": f"{value_col_name}_n", "n_unique": f"{value_col_name}_nposts"})
        return agg

    d_agg = aggregate(delivers, "pre_deliver")
    o_agg = aggregate(opens, "pre_open")

    # Build a per-user dataframe indexed by row position to preserve df alignment
    feat = pd.DataFrame({"email": email_lower.values})
    feat = feat.merge(d_agg, on="email", how="left").merge(o_agg, on="email", how="left")
    feat = feat.fillna(0)
    # window_days and raw counts both leak: paid users had short windows by definition.
    # Only ratio features that are INVARIANT to window length are safe.
    #   pre_open_rate = unique posts opened / unique posts delivered (in window)
    # This says "of the emails that reached them while still free, what fraction did
    # they open?" — same scale whether window is 2 days or 90 days.
    feat["pre_open_rate"] = feat["pre_open_nposts"] / feat["pre_deliver_nposts"].clip(lower=1)
    # Did they receive ANY emails in their pre-window? (a tiny minority of paid users
    # converted before any post was delivered to them — these get NaN-equivalent zero
    # on rate, so flag with a binary so the model can distinguish "0 because new" vs
    # "0 because disengaged".)
    feat["pre_had_delivery"] = (feat["pre_deliver_nposts"] > 0).astype(int)
    # Returns 4 cols: 2 model-safe ratios + 2 raw counts (display-only — caller
    # MUST select only the safe subset before passing to the model).
    return feat[["pre_open_rate", "pre_had_delivery", "pre_deliver_nposts", "pre_open_nposts"]]


def build_feature_matrix(df, mode, post_events=None):
    """mode = 'lookalike' (full features) or 'strict' (signup-time + leak-free
    pre-conversion engagement from S_posts/). post_events = (delivers, opens) tuple,
    required for strict mode."""
    assert mode in {"lookalike", "strict"}
    feat = pd.DataFrame(index=df.index)

    # Static / signup-time (both modes)
    feat["tenure_days"] = days_since(df["signup_date"])
    feat["signup_source"] = df["signup_source"].fillna("missing")
    feat["sub_source_free"] = df["Subscription source (free)"].fillna("missing")
    feat["bestseller"] = df["Bestseller"].fillna(0).astype(float)
    feat["email_disabled"] = (df["sel_email_disabled"] == True).astype(int)
    feat["country_freq"] = freq_encode(df["country"], min_count=50)
    feat["state_freq"] = freq_encode(df["state"], min_count=20)
    feat["referrer_freq"] = freq_encode(referrer_domain(df["ck_referrer"]), min_count=5)

    tag_df, tag_names = tag_binarize(df["ck_tags"], min_count=30)
    feat = pd.concat([feat, tag_df], axis=1)

    if mode == "lookalike":
        # Engagement counters (raw) — flagged as leak-prone but kept
        eng_cols = [
            "Emails received (6mo)", "Emails dropped (6mo)",
            "num_emails_opened", "Emails opened (6mo)",
            "Emails opened (7d)", "Emails opened (30d)",
            "Links clicked",
            "Unique emails seen (6mo)", "Unique emails seen (7d)", "Unique emails seen (30d)",
            "Post views", "Post views (7d)", "Post views (30d)",
            "Unique posts seen", "Unique posts seen (7d)", "Unique posts seen (30d)",
            "Comments", "Comments (7d)", "Comments (30d)",
            "Shares", "Shares (7d)", "Shares (30d)",
            "Subscriptions gifted", "Days active (30d)", "Activity",
        ]
        for c in eng_cols:
            feat[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

        # Engineered rates
        feat["open_rate_6mo"] = (
            feat["Emails opened (6mo)"] / feat["Emails received (6mo)"].clip(lower=1)
        )
        feat["click_rate"] = (
            feat["Links clicked"] / feat["num_emails_opened"].clip(lower=1)
        )
        feat["post_density_6mo"] = (
            feat["Unique posts seen"] / feat["Unique emails seen (6mo)"].clip(lower=1)
        )

        # Recency
        feat["days_since_last_open"] = days_since(df["Last email open"]).fillna(9999)
        feat["days_since_last_click"] = days_since(df["Last clicked at"]).fillna(9999)

    if mode == "strict":
        assert post_events is not None, "strict mode needs post_events"
        delivers, opens = post_events
        pre = compute_pre_conversion_features(df, delivers, opens)
        pre.index = df.index
        # Select ONLY the model-safe leak-free ratios. Raw counts leak via window length.
        feat = pd.concat([feat, pre[["pre_open_rate", "pre_had_delivery"]]], axis=1)

    return feat


def make_pipeline(model_kind, feat):
    cat_cols = ["signup_source", "sub_source_free"]
    num_cols = [c for c in feat.columns if c not in cat_cols]
    if model_kind == "logreg":
        pre = ColumnTransformer([
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])
        clf = LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=RNG, solver="lbfgs"
        )
    elif model_kind == "gbm":
        pre = ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])
        clf = HistGradientBoostingClassifier(
            class_weight="balanced", max_iter=500, early_stopping=True,
            random_state=RNG,
        )
    return Pipeline([("pre", pre), ("clf", clf)])


def precision_at_k(y_true, scores, k):
    order = np.argsort(-scores)[:k]
    return float(y_true.iloc[order].mean()) if hasattr(y_true, "iloc") else float(y_true[order].mean())


def evaluate(X, y, model_kind, label):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
    pr_aucs, roc_aucs = [], []
    p_at = {50: [], 100: [], 250: []}
    oof = np.zeros(len(y))
    for tr, te in cv.split(X, y):
        pipe = make_pipeline(model_kind, X)
        pipe.fit(X.iloc[tr], y.iloc[tr])
        proba = pipe.predict_proba(X.iloc[te])[:, 1]
        oof[te] = proba
        pr_aucs.append(average_precision_score(y.iloc[te], proba))
        roc_aucs.append(roc_auc_score(y.iloc[te], proba))
        for k in p_at:
            k_eff = min(k, len(te))
            p_at[k].append(precision_at_k(y.iloc[te].values, proba, k_eff))
    print(f"{label:35s}  PR-AUC = {np.mean(pr_aucs):.3f} ± {np.std(pr_aucs):.3f}   "
          f"ROC-AUC = {np.mean(roc_aucs):.3f} ± {np.std(roc_aucs):.3f}")
    for k in p_at:
        print(f"  P@{k:3d} = {np.mean(p_at[k]):.3f} ± {np.std(p_at[k]):.3f}")
    return {
        "label": label, "oof": oof,
        "pr_auc": np.mean(pr_aucs), "pr_auc_std": np.std(pr_aucs),
        "roc_auc": np.mean(roc_aucs), "roc_auc_std": np.std(roc_aucs),
        "p_at_k": {k: np.mean(v) for k, v in p_at.items()},
    }


def main():
    df = load_data()
    y = build_target(df)
    print(f"n = {len(df):,}  positives = {y.sum()}  prevalence = {y.mean():.4%}")
    print()

    post_events = load_post_events()
    print(f"loaded {len(post_events[0]):,} delivers + {len(post_events[1]):,} opens events")
    print()

    results = {}
    for mode in ("lookalike", "strict"):
        X = build_feature_matrix(df, mode, post_events=post_events if mode == "strict" else None)
        print(f"--- {mode.upper()} ({X.shape[1]} features) ---")
        for kind in ("logreg", "gbm"):
            results[(mode, kind)] = evaluate(X, y, kind, f"{mode}/{kind}")
        print()

    # Best lookalike model — score free users
    best = results[("lookalike", "gbm")]
    print(f"Best lookalike GBM PR-AUC = {best['pr_auc']:.3f}")

    # Sanity check no LEAK_COLS in features
    X_full = build_feature_matrix(df, "lookalike")
    leak_in_feat = [c for c in LEAK_COLS if c in X_full.columns]
    assert not leak_in_feat, f"LEAK present: {leak_in_feat}"
    print("Leakage check passed.")


if __name__ == "__main__":
    main()
