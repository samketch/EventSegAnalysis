# =====================================================================
# ttest_PCA_within_vs_across_timepoints.py
# =====================================================================
# Runs independent-samples t-tests comparing PCA scores
# between within-event (1) and across-event (0) timepoints.
#
# Input:
#   C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\merged\PCA_withinAcross_timepoints.csv
# Output:
#   C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\within_across_ttests\t-test_perPCA_timepoints.csv
# =====================================================================

import os
import pandas as pd
from scipy.stats import ttest_ind
import csv

# ----------------------------------------------------------
# Paths
# ----------------------------------------------------------
input_csv = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\merged\PCA_withinAcross_timepoints.csv"
output_dir = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA_vs_Events\within_across_ttests"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "t-test_perPCA_timepoints.csv")

# ----------------------------------------------------------
# Load data
# ----------------------------------------------------------
df = pd.read_csv(input_csv)
if "Within_or_Across" not in df.columns:
    raise RuntimeError("Missing Within_or_Across column in input file.")

# ----------------------------------------------------------
# Run t-tests for each PCA component
# ----------------------------------------------------------
results = []
pca_cols = [c for c in df.columns if c.startswith("Mean_PCA_")]

for col in pca_cols:
    w = df.loc[df["Within_or_Across"] == 1, col].dropna()
    a = df.loc[df["Within_or_Across"] == 0, col].dropna()

    if len(w) < 2 or len(a) < 2:
        print(f"⚠️ Not enough data for {col}, skipping.")
        continue

    t, p = ttest_ind(w, a, equal_var=False)
    print(f"{col}: t={t:.3f}, p={p:.4f} (n_within={len(w)}, n_across={len(a)})")

    results.append([col, t, p, len(w), len(a)])

# ----------------------------------------------------------
# Save results to CSV
# ----------------------------------------------------------
with open(output_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Variable", "t", "p", "n_within", "n_across"])
    writer.writerows(results)

print("--------------------------------------------------")
print(f"✅ Saved t-test results to:\n{output_path}")
print(f"Tested {len(results)} PCA components.")
print("--------------------------------------------------")
