import pandas as pd
import statsmodels.formula.api as smf
import numpy as np
import os
import statsmodels.api as sm


DATA_PATH = os.path.join("data", "PCA_Gradient_EventSeg_analysis_ready.csv")
OUTDIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\NEW Analysis\Event_seg_models"


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["idno"] = df["idno"].astype(str)
    df["VideoName"] = df["VideoName"].astype(str)
    return df


# ============================================================
# Utility: fit model, print summary, save readable output
# ============================================================

def run_lmm(formula, df, name):
    print("\n===================================================")
    print("MODEL:", formula)
    print("===================================================\n")

    model = smf.mixedlm(
        formula=formula,
        data=df,
        groups=df["idno"],
        re_formula="1"
    )

    res = model.fit(method="lbfgs", maxiter=500)
    print(res.summary())

    # ensure directory exists
    os.makedirs(OUTDIR, exist_ok=True)

    # write summary text
    outpath = os.path.join(OUTDIR, f"{name}_LMM_results.txt")
    with open(outpath, "w") as f:
        f.write(res.summary().as_text())

    print(f"\nSaved model summary to: {outpath}\n")

    return res


# ============================================================
# Utility: logistic model for binary boundaries
# ============================================================

def run_glm(formula, df, name):
    print("\n===================================================")
    print("LOGISTIC MODEL:", formula)
    print("===================================================\n")

    model = smf.glm(
        formula=formula,
        data=df,
        family=sm.families.Binomial()
    )

    res = model.fit()
    print(res.summary())

    # save output
    os.makedirs(OUTDIR, exist_ok=True)
    outpath = os.path.join(OUTDIR, f"{name}_logistic_results.txt")
    with open(outpath, "w") as f:
        f.write(res.summary().as_text())

    print(f"\nSaved model summary to: {outpath}\n")

    return res


# ============================================================
# 1. KDE ~ global PCA–gradient coupling
# ============================================================

def model_global_coupling(df):
    return run_lmm("KDE_density ~ pca_grad_dot_all", df, "global_coupling")


# ============================================================
# 2. KDE ~ specific PCA–gradient pairings
# ============================================================

def model_specific_coupling(df):
    return run_lmm(
        "KDE_density ~ PCA1_grad3 + PCA2_grad5 + PCA3_grad5",
        df,
        "specific_coupling"
    )


# ============================================================
# 3. KDE ~ dynamic change in coupling (derivative)
# ============================================================

def model_coupling_derivative(df):
    return run_lmm("KDE_density ~ pca_grad_dot_all_diff", df, "coupling_derivative")


# ============================================================
# 4. KDE ~ lagged coupling (temporal precedence)
# ============================================================

def model_coupling_lag(df):
    return run_lmm("KDE_density ~ pca_grad_dot_all_lag1", df, "lagged_coupling")


# ============================================================
# 5. Logistic boundary model
# ============================================================

def model_boundary_logistic(df):
    return run_glm("is_boundary ~ pca_grad_dot_all", df, "boundary_logistic")


# ============================================================
# 6. Combined model with all predictors together
# ============================================================

def model_combined(df):
    formula = (
        "KDE_density ~ "
        "pca_grad_dot_all + "
        "PCA1_grad3 + PCA2_grad5 + PCA3_grad5 + "
        "pca_grad_dot_all_diff + "
        "pca_grad_dot_all_lag1"
    )
    return run_lmm(formula, df, "combined_model")


# ============================================================
# MAIN
# ============================================================

def main():
    df = load_data()

    print("\n========== Running models ==========\n")

    res_global = model_global_coupling(df)
    res_specific = model_specific_coupling(df)
    res_derivative = model_coupling_derivative(df)
    res_lag = model_coupling_lag(df)
    res_logit = model_boundary_logistic(df)
    res_combined = model_combined(df)

    # ========================================================
    # Save AIC comparison table
    # ========================================================

    aic_table = pd.DataFrame({
        "model": [
            "global",
            "specific",
            "derivative",
            "lagged",
            "logistic",
            "combined"
        ],
        "AIC": [
            res_global.aic,
            res_specific.aic,
            res_derivative.aic,
            res_lag.aic,
            res_logit.aic,
            res_combined.aic,
        ]
    })

    aic_path = os.path.join(OUTDIR, "model_AIC_comparison.csv")
    aic_table.to_csv(aic_path, index=False)

    print("\nSaved AIC comparison to:", aic_path)

    print("\nAll models complete.\n")


if __name__ == "__main__":
    main()
