import os
import numpy as np
import pandas as pd
from itertools import combinations
from collections import defaultdict

import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.oneway import anova_oneway  # Welch ANOVA
from scipy.stats import ttest_ind

# ---------------- CONFIG ----------------
LINGER_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\raw\lingering_response"
OUT_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\Lingering\anova_outputs\robust_anova_outputs"
MIN_COUNT = 3
N_PERM = 1000
N_BOOT = 1000
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------- LOAD ----------------
all_df = []
for fname in os.listdir(LINGER_DIR):
    if fname.endswith("_linger.csv"):
        df = pd.read_csv(os.path.join(LINGER_DIR, fname))
        df["ParticipantID"] = df["ParticipantID"].astype(str)
        df["VideoName"] = df["VideoName"].astype(str)
        df["Response"] = pd.to_numeric(df["Response"], errors="coerce")
        all_df.append(df)
data = pd.concat(all_df, ignore_index=True).dropna(subset=["Response"])

# Descriptives for all
desc_all = (
    data.groupby("VideoName")["Response"]
    .agg(count="count", mean="mean", std="std", sem=lambda x: x.std(ddof=1)/np.sqrt(len(x)))
    .reset_index().sort_values("mean", ascending=False)
)
desc_all.to_csv(os.path.join(OUT_DIR, "descriptives_all.csv"), index=False)

# ---------------- FILTER ----------------
counts = data["VideoName"].value_counts()
keep = counts[counts >= MIN_COUNT].index
excluded = sorted(list(set(counts.index) - set(keep)))
df = data[data["VideoName"].isin(keep)].copy()

# Stop if too few groups
if df["VideoName"].nunique() < 2:
    raise ValueError("Fewer than two videos meet the minimum count.")

# Save filtered descriptives
desc_filt = (
    df.groupby("VideoName")["Response"]
    .agg(count="count", mean="mean", std="std", sem=lambda x: x.std(ddof=1)/np.sqrt(len(x)))
    .reset_index().sort_values("mean", ascending=False)
)
desc_filt.to_csv(os.path.join(OUT_DIR, "descriptives_filtered.csv"), index=False)

# ---------------- CLASSIC ANOVA ----------------
model = ols("Response ~ C(VideoName)", data=df).fit()
anova_cls = sm.stats.anova_lm(model, typ=2)
# Effect sizes
ss_between = anova_cls.loc["C(VideoName)", "sum_sq"]
ss_resid = anova_cls.loc["Residual", "sum_sq"]
ss_total = ss_between + ss_resid
df_between = anova_cls.loc["C(VideoName)", "df"]
df_resid = anova_cls.loc["Residual", "df"]
eta_sq = ss_between / ss_total if ss_total > 0 else np.nan
omega_sq = (ss_between - df_between * (ss_resid/df_resid)) / (ss_total + (ss_resid/df_resid)) if df_resid > 0 else np.nan
anova_cls_out = anova_cls.copy()
anova_cls_out.loc["Effect sizes", "eta_squared"] = eta_sq
anova_cls_out.loc["Effect sizes", "omega_squared"] = omega_sq
anova_cls_out.to_csv(os.path.join(OUT_DIR, "anova_classic.csv"))

# ---------------- WELCH ANOVA ----------------
groups = [g["Response"].values for _, g in df.groupby("VideoName")]
welch = anova_oneway(groups, use_var="unequal", welch_correction=True)
welch_df = pd.DataFrame({
    "statistic": [welch.statistic], "df": [welch.df], "p_value": [welch.pvalue], "method": ["Welch ANOVA"]
})
welch_df.to_csv(os.path.join(OUT_DIR, "anova_welch.csv"), index=False)

# ---------------- PERMUTATION ANOVA ----------------
# Compute observed F from classic model
F_obs = anova_cls.loc["C(VideoName)", "F"]
labels = df["VideoName"].values.copy()
y = df["Response"].values.copy()

rng = np.random.default_rng(12345)
count_ge = 0
for _ in range(N_PERM):
    perm_labels = rng.permutation(labels)
    perm_df = pd.DataFrame({"Response": y, "VideoName": perm_labels})
    perm_model = ols("Response ~ C(VideoName)", data=perm_df).fit()
    perm_anova = sm.stats.anova_lm(perm_model, typ=2)
    F_perm = perm_anova.loc["C(VideoName)", "F"]
    if F_perm >= F_obs:
        count_ge += 1
p_perm = (count_ge + 1) / (N_PERM + 1)
perm_out = pd.DataFrame({"F_observed": [F_obs], "p_perm": [p_perm], "n_perm": [N_PERM]})
perm_out.to_csv(os.path.join(OUT_DIR, "anova_permutation.csv"), index=False)

# ---------------- PAIRWISE PERMUTATION TESTS ----------------
def perm_t_pvalue(x, y, n_perm=10000, seed=123):
    rng = np.random.default_rng(seed)
    x = np.asarray(x); y = np.asarray(y)
    obs = np.mean(x) - np.mean(y)
    pooled = np.concatenate([x, y])
    n_x = len(x)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        x_p = pooled[:n_x]; y_p = pooled[n_x:]
        diff = np.mean(x_p) - np.mean(y_p)
        if abs(diff) >= abs(obs):
            count += 1
    return (count + 1) / (n_perm + 1), obs

def holm_correction(pvals):
    # Holm step down
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    for k, i in enumerate(order):
        adjusted[i] = max(pvals[order[:k+1]]) * (m - k)
    return np.minimum(adjusted, 1.0)

pairs = list(combinations(sorted(df["VideoName"].unique()), 2))
pair_rows = []
boot_rows = []
for a, b in pairs:
    xa = df.loc[df["VideoName"] == a, "Response"].values
    xb = df.loc[df["VideoName"] == b, "Response"].values
    p_pair, diff_obs = perm_t_pvalue(xa, xb, n_perm=N_PERM, seed=abs(hash((a,b))) % 2**32)
    # bootstrap CI for mean difference
    rng = np.random.default_rng(abs(hash((a,b,"boot"))) % 2**32)
    boots = []
    for _ in range(N_BOOT):
        ba = rng.choice(xa, size=len(xa), replace=True)
        bb = rng.choice(xb, size=len(xb), replace=True)
        boots.append(np.mean(ba) - np.mean(bb))
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    pair_rows.append({"A": a, "B": b, "mean_diff_A_minus_B": diff_obs, "p_perm_two_tailed": p_pair,
                      "nA": len(xa), "nB": len(xb)})
    boot_rows.append({"A": a, "B": b, "ci_low_95": ci_low, "ci_high_95": ci_high})

pair_df = pd.DataFrame(pair_rows)
if len(pair_df):
    pair_df["p_perm_holm"] = holm_correction(pair_df["p_perm_two_tailed"].values)
pair_df.to_csv(os.path.join(OUT_DIR, "pairwise_perm_holm.csv"), index=False)
pd.DataFrame(boot_rows).to_csv(os.path.join(OUT_DIR, "pairwise_bootstrap_cis.csv"), index=False)

# ---------------- SHORT SUMMARY ----------------
print("Excluded (n < 3):", excluded if excluded else "None")
print("Videos included:", sorted(df['VideoName'].unique().tolist()))
print("\nClassic ANOVA:\n", anova_cls)
print(f"Eta^2 = {eta_sq:.3f}, Omega^2 = {omega_sq:.3f}")
print("\nWelch ANOVA:\n", welch_df)
print("\nPermutation ANOVA: F =", round(F_obs,3), "p_perm =", round(p_perm,4), "with", N_PERM, "permutations")
print("\nPairwise permutation tests with Holm adjustment saved to:", os.path.join(OUT_DIR, "pairwise_perm_holm.csv"))
print("Bootstrap CIs saved to:", os.path.join(OUT_DIR, "pairwise_bootstrap_cis.csv"))
print("All outputs in:", OUT_DIR)

import statsmodels.api as sm
import matplotlib.pyplot as plt

# Fit your model
model = sm.OLS.from_formula("Response ~ C(VideoName)", data=filtered).fit()

# Q–Q plot of residuals
sm.qqplot(model.resid, line='45', fit=True)
plt.title("Q–Q Plot of ANOVA Residuals")
plt.xlabel("Theoretical Quantiles")
plt.ylabel("Sample Quantiles")
plt.show()


from scipy.stats import bartlett

grouped = [g["Response"].values for _, g in filtered.groupby("VideoName")]
bart_stat, bart_p = bartlett(*grouped)
print(f"Bartlett’s test: χ² = {bart_stat:.3f}, p = {bart_p:.4f}")


fitted_vals = model.fittedvalues
residuals = model.resid

plt.scatter(fitted_vals, residuals, color="steelblue", edgecolor="k")
plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.title("Residuals vs. Fitted Values")
plt.xlabel("Fitted Values")
plt.ylabel("Residuals")
plt.show()

