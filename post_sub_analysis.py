import pandas as pd
import matplotlib.pyplot as plt

WINDOW = pd.Timedelta(days=3)

posts = pd.read_csv("S_posts.csv")
subs = pd.read_csv("cleaned_S_CK_v3.csv")

posts = posts[posts["is_published"]].copy()
posts["post_date"] = pd.to_datetime(posts["post_date"], utc=True)
posts = posts.dropna(subset=["post_date"]).sort_values("post_date").reset_index(drop=True)

subs["signup_date"] = pd.to_datetime(subs["signup_date"], utc=True)
subs["Paid upgrade date"] = pd.to_datetime(subs["Paid upgrade date"], utc=True, errors="coerce")

# Comp/Gift/Author are not organic conversion signal; bucket them as Other and exclude from Free/Paid splits.
type_map = {
    "Free": "Free",
    "Monthly Subscriber": "Paid",
    "Yearly Subscriber": "Paid",
    "Comp": "Other",
    "Gift": "Other",
    "Author": "Other",
}
subs["sub_type"] = subs["Type"].str.strip().map(type_map).fillna("Other")

def make_tag(row):
    short = " ".join(str(row["title"]).split()[:4])
    return f"{short} ({row['post_date'].strftime('%b %d')})"

posts["tag"] = posts.apply(make_tag, axis=1)

def attribute(date_series, mask=None):
    """Attribute each non-null date to the most recent post within WINDOW (one-to-one)."""
    s = date_series.where(mask) if mask is not None else date_series
    s = s.dropna().sort_values()
    if s.empty:
        return pd.Series(0, index=posts["tag"])
    matched = pd.merge_asof(
        pd.DataFrame({"date": s.reset_index(drop=True)}),
        posts[["post_date", "tag"]].rename(columns={"post_date": "date"}),
        on="date",
        direction="backward",
        tolerance=WINDOW,
    )
    counts = matched.dropna(subset=["tag"]).groupby("tag").size()
    return counts.reindex(posts["tag"], fill_value=0)

free_mask = subs["sub_type"] == "Free"
paid_mask = subs["sub_type"] == "Paid"

charts = [
    ("All Signups\n(by signup date)", attribute(subs["signup_date"])),
    ("Free → Paid Upgrades\n(upgrade within 3 days of post — co-occurrence, not necessarily causal)",
     attribute(subs["Paid upgrade date"])),
    ("Free Signups\n(by signup date)", attribute(subs["signup_date"], free_mask)),
    ("Paid Signups\n(by signup date)", attribute(subs["signup_date"], paid_mask)),
]

for title, s in charts:
    print(title.replace("\n", " "))
    print(s.sort_values(ascending=False).to_string())
    print()

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "Subscribers Attributed to Posts (3-Day Window, Each Signup → Most Recent Post)",
    fontsize=14,
)

for ax, (title, s) in zip(axes.flat, charts):
    s = s.sort_values(ascending=True)  # ascending so largest renders at top of barh
    ax.barh(s.index, s.values, color="#4C72B0")
    for i, v in enumerate(s.values):
        if v > 0:
            ax.text(v, i, f" {v}", va="center", fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Subscribers attributed")
    ax.tick_params(axis="y", labelsize=9)
    ax.margins(x=0.15)

plt.tight_layout(rect=[0, 0, 1, 0.96])  #lint:ignore
plt.savefig("post_sub_analysis.png", dpi=150, bbox_inches="tight")
print("Saved to post_sub_analysis.png")
plt.show()
