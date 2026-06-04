import pandas as pd
import statsmodels.formula.api as smf

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

data_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords_with_KDE_PCA.csv"
df = pd.read_csv(data_path)

# Drop missing values
df = df.dropna()

# ------------------------------------------------------------
# Identify columns to z score
# ------------------------------------------------------------

PCA_cols = ["PCA_1", "PCA_2", "PCA_3", "PCA_4", "PCA_5"]
grad_cols = ["gradient_1", "gradient_2", "gradient_3", "gradient_4", "gradient_5"]

all_to_z = PCA_cols + grad_cols

# ------------------------------------------------------------
# Z score predictors
# ------------------------------------------------------------

for col in all_to_z:
    df[col + "_z"] = (df[col] - df[col].mean()) / df[col].std(ddof=0)

# ------------------------------------------------------------
# Define formula with z scored variables
# ------------------------------------------------------------

#formula = "BoundaryDensity ~ " + " + ".join([col + "_z" for col in all_to_z])

formula = "BoundaryDensity ~ gradient_3_z + PCA_1_z  + PCA_2_z + PCA_3_z + gradient_3_z:PCA_1_z + gradient_3_z:PCA_2_z + gradient_3_z:PCA_3_z"
# ------------------------------------------------------------
# Fit Linear Mixed Model with Video random intercept
# ------------------------------------------------------------

model = smf.mixedlm(
    formula=formula,
    data=df,
    groups=df["VideoName"],
    re_formula="1"
)

result = model.fit(method="lbfgs", maxiter=500)

# ------------------------------------------------------------
# Print LMM summary
# ------------------------------------------------------------

print("\n=== LMM Summary ===\n")
print(result.summary())

# ------------------------------------------------------------
# Significant terms
# ------------------------------------------------------------

def print_significant_terms(result, alpha=0.05):
    print(f"\n=== Significant Terms (p < {alpha}) ===\n")

    out = pd.DataFrame({
        "term": result.params.index,
        "coef": result.params.values,
        "p": result.pvalues.values
    })

    sig = out[out["p"] < alpha].sort_values("p")

    if len(sig) == 0:
        print("No significant terms.")
    else:
        print(sig)

print_significant_terms(result)
