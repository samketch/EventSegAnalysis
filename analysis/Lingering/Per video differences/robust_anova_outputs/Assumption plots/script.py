import os
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import bartlett

# =====================================
# CONFIG
# =====================================
DATA_PATH = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\Lingering\combined_filtered.csv"
# The CSV should have at least columns: Response, VideoName
OUT_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\Lingering\anova_outputs\robust_anova_outputs\Assumption plots"
os.makedirs(OUT_DIR, exist_ok=True)

# =====================================
# LOAD DATA
# =====================================
filtered = pd.read_csv(DATA_PATH)

# =====================================
# FIT MODEL
# =====================================
model = sm.OLS.from_formula("Response ~ C(VideoName)", data=filtered).fit()

# =====================================
# Q–Q PLOT
# =====================================
fig = sm.qqplot(model.resid, line="45", fit=True)
plt.title("Q–Q Plot of ANOVA Residuals")
plt.xlabel("Theoretical Quantiles")
plt.ylabel("Sample Quantiles")
qq_path = os.path.join(OUT_DIR, "qq_plot_residuals.png")
plt.tight_layout()
plt.savefig(qq_path, dpi=300)
plt.close()
print(f"Saved Q–Q plot to: {qq_path}")

# =====================================
# BARTLETT TEST
# =====================================
grouped = [g["Response"].dropna().values for _, g in filtered.groupby("VideoName")]
bart_stat, bart_p = bartlett(*grouped)
bart_df = pd.DataFrame({
    "Test": ["Bartlett test for equal variances"],
    "Chi2": [bart_stat],
    "p_value": [bart_p]
})
bart_path = os.path.join(OUT_DIR, "bartlett_test.csv")
bart_df.to_csv(bart_path, index=False)
print(f"Saved Bartlett test results to: {bart_path}")

# =====================================
# RESIDUALS VS FITTED PLOT
# =====================================
fitted_vals = model.fittedvalues
residuals = model.resid

plt.figure()
plt.scatter(fitted_vals, residuals, color="steelblue", edgecolor="k")
plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.title("Residuals vs Fitted Values")
plt.xlabel("Fitted Values")
plt.ylabel("Residuals")
plt.tight_layout()
resid_plot_path = os.path.join(OUT_DIR, "residuals_vs_fitted.png")
plt.savefig(resid_plot_path, dpi=300)
plt.close()
print(f"Saved residuals vs fitted plot to: {resid_plot_path}")

# =====================================
# SUMMARY FILE
# =====================================
summary_path = os.path.join(OUT_DIR, "model_summary.txt")
with open(summary_path, "w") as f:
    f.write(model.summary().as_text())
print(f"Saved model summary to: {summary_path}")

print("\nDiagnostics complete.")
print(f"Outputs saved in: {OUT_DIR}")
