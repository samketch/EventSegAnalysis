import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ---------------- CONFIG ----------------
FAKEBOUNDARY_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA_vs_Events\Within_Across\Fake_Boundary_Sequential"
OUT_DIR = os.path.join(FAKEBOUNDARY_DIR, "Figures_Differences")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- LOAD DATA ----------------
df = pd.read_csv(os.path.join(FAKEBOUNDARY_DIR, "ALL_summary.csv"))
df["difference"] = df["within_mean"] - df["across_mean"]

# ---------------- PER-PCA STATS + T-TESTS ----------------
rows = []
for pca, sub in df.groupby("PCA"):
    mean_diff = sub["difference"].mean()
    sd = sub["difference"].std(ddof=1)
    n = len(sub)
    se = sd / np.sqrt(n)
    # paired t-test on within vs across across videos
    t, p = stats.ttest_rel(sub["within_mean"], sub["across_mean"])
    rows.append({"PCA": pca, "mean_diff": mean_diff, "sd": sd, "se": se, "n": n, "t": t, "p": p})

stats_df = pd.DataFrame(rows)
stats_df.to_csv(os.path.join(OUT_DIR, "perPCA_difference_stats.csv"), index=False)

# ---------------- PLOT ----------------
plt.figure(figsize=(7,5))
sns.barplot(
    data=stats_df,
    x="PCA", y="mean_diff",
    palette="coolwarm", edgecolor="k",
    linewidth=1, alpha=0.85
)
plt.errorbar(
    x=np.arange(len(stats_df)),
    y=stats_df["mean_diff"],
    yerr=stats_df["se"],
    fmt="none", ecolor="black", capsize=4, linewidth=1.5
)

plt.axhline(0, color="gray", linestyle="--", linewidth=1)
plt.title("Within − Across Similarity per PCA (±1 SE)")
plt.ylabel("Mean difference (Within − Across)")
plt.xlabel("PCA Component")

# Optional: add per-PCA p-value text above bars
for i, row in stats_df.iterrows():
    plt.text(i, row["mean_diff"] + row["se"]*1.3,
             f"p={row['p']:.3g}", ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "PerPCA_Difference_SE_with_p.png"), dpi=300)
plt.close()

# ---------------- GLOBAL TEST ----------------
t_global, p_global = stats.ttest_rel(df["within_mean"], df["across_mean"])
cohen_d = df["difference"].mean() / df["difference"].std(ddof=1)
print(f"Global test: t = {t_global:.3f}, p = {p_global:.5f}, Cohen's d = {cohen_d:.3f}")
print(f"✅ Outputs saved to: {OUT_DIR}")
