import os
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols

# ----------------------------------------------------------
# CONFIG
# ----------------------------------------------------------
LINGER_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\raw\lingering_response"
OUTPUT_PATH = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\Lingering\lingering_summary.csv"

# ----------------------------------------------------------
# LOAD AND COMBINE
# ----------------------------------------------------------
all_data = []
for file in os.listdir(LINGER_DIR):
    if file.endswith("_linger.csv"):
        df = pd.read_csv(os.path.join(LINGER_DIR, file))
        all_data.append(df)

data = pd.concat(all_data, ignore_index=True)

# ----------------------------------------------------------
# DESCRIPTIVE STATS
# ----------------------------------------------------------
summary = (
    data.groupby("VideoName")["Response"]
    .agg(["count", "mean", "std", "sem"])
    .reset_index()
    .sort_values("mean", ascending=False)
)

print("\n=== Average lingering response by video ===")
print(summary)

summary.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved summary to: {OUTPUT_PATH}")

# ----------------------------------------------------------
# ANOVA
# ----------------------------------------------------------
model = ols("Response ~ C(VideoName)", data=data).fit()
anova_table = sm.stats.anova_lm(model, typ=2)

print("\n=== ANOVA results ===")
print(anova_table)

# Optional: post-hoc pairwise comparisons (Tukey HSD)
from statsmodels.stats.multicomp import pairwise_tukeyhsd

tukey = pairwise_tukeyhsd(endog=data["Response"],
                          groups=data["VideoName"],
                          alpha=0.05)
print("\n=== Tukey HSD post-hoc comparisons ===")
print(tukey.summary())
