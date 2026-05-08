"""Visualize pre-conversion email open rate by eventual paid/free outcome.
pre_open_rate = unique posts opened / unique posts delivered, restricted to the
window before each user converted (or to today, if still free). Window-invariant
by construction — see predict_paid_lib.compute_pre_conversion_features."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from predict_paid_lib import (
    build_target, compute_pre_conversion_features, load_data, load_post_events,
)

df = load_data()
y = build_target(df)
delivers, opens = load_post_events()
pre = compute_pre_conversion_features(df, delivers, opens)
pre.index = df.index

# Only users who actually received at least one email pre-conversion — otherwise
# pre_open_rate is structurally 0 and the comparison is meaningless.
mask = pre["pre_had_delivery"] == 1
rate = pre.loc[mask, "pre_open_rate"]
label = y.loc[mask]

free = rate[label == 0]
paid = rate[label == 1]

print(f"free users (with pre-window deliveries): {len(free):,}  mean open rate = {free.mean():.3f}")
print(f"paid users (with pre-window deliveries): {len(paid):,}  mean open rate = {paid.mean():.3f}")
print(f"lift: paid is {paid.mean() / free.mean():.2f}x the free mean")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: distribution overlay
bins = np.linspace(0, 1, 26)
axes[0].hist(free, bins=bins, alpha=0.55, label=f"Free (n={len(free):,})",
             color="#888", density=True)
axes[0].hist(paid, bins=bins, alpha=0.7, label=f"Paid (n={len(paid):,})",
             color="#2a9d8f", density=True)
axes[0].axvline(free.mean(), color="#444", linestyle="--", linewidth=1.2,
                label=f"Free mean = {free.mean():.2f}")
axes[0].axvline(paid.mean(), color="#1d6f66", linestyle="--", linewidth=1.5,
                label=f"Paid mean = {paid.mean():.2f}")
axes[0].set_xlabel("pre_open_rate (unique opens / unique deliveries, pre-conversion)")
axes[0].set_ylabel("Density")
axes[0].set_title("Distribution of pre-conversion email open rate")
axes[0].legend(loc="upper center")

# Right: bucketed conversion rate — does open rate predict upgrade?
buckets = pd.cut(rate, bins=[-0.01, 0.0, 0.1, 0.25, 0.5, 0.75, 1.01],
                 labels=["0%", "1-10%", "10-25%", "25-50%", "50-75%", "75-100%"])
g = pd.DataFrame({"bucket": buckets, "paid": label.values})
rates = g.groupby("bucket", observed=True)["paid"].agg(["mean", "size"])
bars = axes[1].bar(rates.index.astype(str), rates["mean"] * 100, color="#2a9d8f")
for bar, n in zip(bars, rates["size"]):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                 f"n={n:,}", ha="center", va="bottom", fontsize=9, color="#444")
axes[1].set_xlabel("pre_open_rate bucket")
axes[1].set_ylabel("Paid conversion rate (%)")
axes[1].set_title("Higher pre-conversion open rate → higher paid conversion")
axes[1].axhline(label.mean() * 100, color="#888", linestyle=":",
                label=f"Overall = {label.mean() * 100:.2f}%")
axes[1].set_ylim(0, max(rates["mean"]) * 100 * 1.18)
axes[1].legend(loc="upper left")

fig.suptitle("Paid users open more pre-conversion emails than free users",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig("pre_open_rate_by_outcome.png", dpi=140, bbox_inches="tight")
print("\nsaved: pre_open_rate_by_outcome.png")
