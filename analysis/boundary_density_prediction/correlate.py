import os
import pandas as pd
import csv
import statsmodels.formula.api as smf
import numpy as np

# ----------------------------------------------------------
# Paths
# ----------------------------------------------------------
df = pd.read_csv(
    r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\merged\PCA_withinAcross_timepoints.csv"
)

output_dir = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\boundary_density_prediction"
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, "BoundaryDensity_predicts_PCA.csv")

# ----------------------------------------------------------
# Run regressions: BoundaryDensity → PCA components
# ----------------------------------------------------------
results = []
pca_cols = [c for c in df.columns if "Mean_PCA" in c]  # Only PCA variables

for col in pca_cols:
    model = smf.ols(f"{col} ~ BoundaryDensity", data=df).fit()

    slope = model.params["BoundaryDensity"]
    r_squared = model.rsquared
    r_value = np.sign(slope) * np.sqrt(r_squared)
    p_value = model.pvalues["BoundaryDensity"]

    print(f"{col}: r = {r_value:.3f}, r² = {r_squared:.3f}, p = {p_value:.5f}")
    results.append([col, r_value, r_squared, p_value])

# ----------------------------------------------------------
# Write to CSV
# ----------------------------------------------------------
with open(output_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Component", "r", "r_squared", "p_value"])
    writer.writerows(results)

print(f"\n✅ Saved results to: {output_path}")
