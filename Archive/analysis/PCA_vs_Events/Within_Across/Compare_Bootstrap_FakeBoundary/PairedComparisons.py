import pandas as pd
import numpy as np
from scipy.stats import ttest_rel

real = pd.read_csv(r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA_vs_Events\Within_Across\Bootstrap\ALL_summary.csv")
fake = pd.read_csv(r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA_vs_Events\Within_Across\Fake_Boundary_Sequential\ALL_summary.csv")

real["diff"] = real["within_mean"] - real["across_mean"]
fake["diff"] = fake["within_mean"] - fake["across_mean"]

merged = pd.merge(real[["PCA","video","diff"]], fake[["PCA","video","diff"]], 
                  on=["PCA","video"], suffixes=("_real","_fake"))
merged["delta"] = merged["diff_real"] - merged["diff_fake"]

rows = []
for pca, sub in merged.groupby("PCA"):
    sub = sub.dropna(subset=["diff_real","diff_fake"])
    if len(sub) < 2:
        rows.append({"PCA": pca, "mean_delta": np.nan, "t": np.nan, "p": np.nan, "n": len(sub)})
        continue

    # check for constant arrays
    if sub["diff_real"].nunique() == 1 and sub["diff_fake"].nunique() == 1:
        rows.append({"PCA": pca, "mean_delta": sub["delta"].mean(), "t": np.nan, "p": np.nan, "n": len(sub)})
        continue

    t, p = ttest_rel(sub["diff_real"], sub["diff_fake"], nan_policy="omit")
    mean_delta = sub["delta"].mean()
    rows.append({"PCA": pca, "mean_delta": mean_delta, "t": t, "p": p, "n": len(sub)})

out_path = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA_vs_Events\Within_Across\Compare_Bootstrap_FakeBoundary\Comparison_real_vs_fake_ttest.csv"
pd.DataFrame(rows).to_csv(out_path, index=False)
print(f"✅ Results saved to {out_path}")
