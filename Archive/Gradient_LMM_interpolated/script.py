import os 
import pandas as pd
import csv
import statsmodels.formula.api as smf

# ----------------------------------------------------------
# Load interpolated data
# ----------------------------------------------------------

df = pd.read_csv(os.getcwd()+r"\data\Interpolated_Gradient_PCA_KDE_timecourse.csv")

# Ensure proper categorical variables
df["idno"] = df["idno"].astype("category")
df["VideoName"] = df["VideoName"].astype("category")

# ----------------------------------------------------------
# Output directory
# ----------------------------------------------------------

output_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\analysis\Gradient_LMM_interpolated"
os.makedirs(output_dir, exist_ok=True)

csv_path = os.path.join(output_dir, "Gradient_LMM_interpolated_results.csv")
txt_path = os.path.join(output_dir, "Gradient_LMM_interpolated_full_summary.txt")

# ----------------------------------------------------------
# Identify PCA columns
# ----------------------------------------------------------

grad_cols = [c for c in df.columns if c.startswith("gradient_")]

# ----------------------------------------------------------
# Run Linear Mixed Models
# PCA_k(t) ~ KDE_density(t) + VideoName + (1 | idno)
# ----------------------------------------------------------

results = []
all_text = []

for grad in grad_cols:

    formula = f"{grad} ~ KDE_density + C(VideoName)"

    print(f"\nRunning LMM for {grad} ...")

    model = smf.mixedlm(
        formula=formula,
        data=df,
        groups=df["idno"],
        re_formula="~1"
    )

    fit = model.fit(method="lbfgs")

    coef = fit.params["KDE_density"]
    p_value = fit.pvalues["KDE_density"]
    intercept = fit.params["Intercept"]

    results.append([grad, coef, p_value, intercept])

    print(f"Finished LMM for {grad}: coef={coef:.4f}, p={p_value:.4f}")

    # Append summary text to the combined string
    all_text.append(f"{grad}\n")
    all_text.append(fit.summary().as_text())
    all_text.append("\n\n")

# ----------------------------------------------------------
# Save CSV summary
# ----------------------------------------------------------

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Gradient", "KDE_coef", "p_value", "Intercept"])
    writer.writerows(results)

print(f"\nSaved interpolated LMM results to: {csv_path}")

# ----------------------------------------------------------
# Save single combined TXT summary
# ----------------------------------------------------------

with open(txt_path, "w") as f:
    f.writelines(all_text)

print(f"Saved full mixed model summary to: {txt_path}")
