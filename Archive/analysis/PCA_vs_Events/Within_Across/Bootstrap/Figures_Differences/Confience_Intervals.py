import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------- CONFIG ----------------
BOOTSTRAP_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA_vs_Events\Within_Across\Bootstrap"
OUT_DIR = os.path.join(BOOTSTRAP_DIR, "Figures_Differences")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- LOAD DATA ----------------
df = pd.read_csv(os.path.join(BOOTSTRAP_DIR, "ALL_summary.csv"))
df = df.dropna(subset=["within_mean", "across_mean"])
df["difference"] = df["within_mean"] - df["across_mean"]

# ---------------- PER-PCA BOOTSTRAP CI ----------------
rows = []
for pca, sub in df.groupby("PCA"):
    diffs = sub["difference"].dropna()
    if len(diffs) < 2:
        print(f"Skipping {pca}: not enough valid rows ({len(diffs)})")
        continue

    mean_diff = np.mean(diffs)
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    sig = not (ci_low <= 0 <= ci_high)

    rows.append({
        "PCA": pca,
        "mean_diff": mean_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n": len(diffs),
        "sig": sig
    })

stats_df = pd.DataFrame(rows)
stats_df.to_csv(os.path.join(OUT_DIR, "perPCA_difference_bootstrap_CI.csv"), index=False)

# ---------------- PLOT ----------------
plt.figure(figsize=(7,5))
sns.barplot(
    data=stats_df,
    x="PCA", y="mean_diff",
    palette="coolwarm", edgecolor="k",
    linewidth=1, alpha=0.85
)

# 95% CI whiskers

plt.errorbar(
    x=np.arange(len(stats_df)),
    y=stats_df["mean_diff"],
    yerr=[stats_df["mean_diff"] - stats_df["ci_low"],
          stats_df["ci_high"] - stats_df["mean_diff"]],
    fmt="none", ecolor="black", capsize=4, linewidth=1.5
)

plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.title("Within − Across Similarity per PCA (Bootstrap 95% CI)")
plt.ylabel("Mean difference (Within − Across)")
plt.xlabel("PCA Component")

# Mark significant bars with asterisk
for i, row in stats_df.iterrows():
    if row["sig"]:
        plt.text(i, row["ci_high"] + 0.05, "*", ha="center", va="bottom", fontsize=14)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "PerPCA_Difference_Bootstrap_CI.png"), dpi=300)
plt.close()

# ---------------- GLOBAL SUMMARY ----------------
global_diff = df["difference"].dropna()
global_mean = np.mean(global_diff)
ci_low, ci_high = np.percentile(global_diff, [2.5, 97.5])
sig = not (ci_low <= 0 <= ci_high)

print(f"Global mean difference: {global_mean:.3f}")
print(f"95% CI: [{ci_low:.3f}, {ci_high:.3f}]")
print(f"Significant: {sig}")
print(f"Outputs saved to: {OUT_DIR}")
