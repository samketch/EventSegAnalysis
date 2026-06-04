import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


DATA_PATH = os.path.join("data", "Interpolated_Gradient_PCA_KDE_timecourse.csv")
OUT_PATH  = os.path.join("data", "PCA_Gradient_EventSeg_analysis_ready.csv")


# ============================================================
# 1. Load and basic cleaning
# ============================================================

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)

    # strip spaces if any
    df["VideoName"] = df["VideoName"].astype(str).str.strip()
    df["idno"] = df["idno"].astype(str).str.strip()

    # sort in a sensible way
    df = df.sort_values(["VideoName", "idno", "Time"]).reset_index(drop=True)

    return df


# ============================================================
# 2. Add standardized PCA and gradient scores
# ============================================================

def add_zscores(df):
    pca_cols = [f"PCA_{i}" for i in range(1, 6)]
    grad_cols = [f"gradient_{i}" for i in range(1, 6)]

    for col in pca_cols + grad_cols:
        mu = df[col].mean()
        sd = df[col].std(ddof=0)
        df[col + "_z"] = (df[col] - mu) / sd

    return df, pca_cols, grad_cols


# ============================================================
# 3. Compute PCA–gradient coupling metrics
# ============================================================

def add_coupling_metrics(df, pca_cols, grad_cols):
    # global 5D dot product per timepoint
    dot_all = np.zeros(len(df))
    for i in range(5):
        p = pca_cols[i] + "_z"
        g = grad_cols[i] + "_z"
        dot_all += df[p].values * df[g].values
    df["pca_grad_dot_all"] = dot_all

    # specific theoretically relevant pairings
    # PCA_1 (intrusive distraction) x gradient_3
    df["PCA1_grad3"] = df["PCA_1_z"] * df["gradient_3_z"]

    # PCA_2 (sensory engagement) x gradient_5
    df["PCA2_grad5"] = df["PCA_2_z"] * df["gradient_5_z"]

    # PCA_3 (episodic) x gradient_5 as in paper
    df["PCA3_grad5"] = df["PCA_3_z"] * df["gradient_5_z"]

    return df


# ============================================================
# 4. Derivatives and lagged predictors
# ============================================================

def add_derivatives_and_lags(df):
    group_keys = ["VideoName", "idno"]

    def add_diff(col, new_name):
        df[new_name] = df.groupby(group_keys)[col].diff()

    def add_lag(col, new_name, lag=1):
        df[new_name] = df.groupby(group_keys)[col].shift(lag)

    # KDE derivative
    add_diff("KDE_density", "KDE_density_diff")

    # coupling derivative
    add_diff("pca_grad_dot_all", "pca_grad_dot_all_diff")
    add_diff("PCA1_grad3", "PCA1_grad3_diff")
    add_diff("PCA2_grad5", "PCA2_grad5_diff")
    add_diff("PCA3_grad5", "PCA3_grad5_diff")

    # lags, for temporal prediction of upcoming boundaries
    add_lag("pca_grad_dot_all", "pca_grad_dot_all_lag1", lag=1)
    add_lag("pca_grad_dot_all", "pca_grad_dot_all_lag2", lag=2)

    # drop leading NA rows created by diff/lag if desired
    df = df.dropna().reset_index(drop=True)

    return df


# ============================================================
# 5. Optional: binary boundary flag
# ============================================================

def add_binary_boundaries(df, quantile=0.9):
    # mark the top X percent of KDE as boundaries
    thr = df["KDE_density"].quantile(quantile)
    df["is_boundary"] = (df["KDE_density"] >= thr).astype(int)
    df["boundary_threshold"] = thr
    return df


# ============================================================
# 6. Some example mixed models in Python (sanity checks)
# ============================================================

def run_example_models(df):
    print("\n=== LMM: KDE_density ~ PCA–gradient dot product (global) ===")
    m1 = smf.mixedlm(
        "KDE_density ~ pca_grad_dot_all",
        data=df,
        groups=df["idno"],
        re_formula="1"
    ).fit(method="lbfgs", maxiter=500)
    print(m1.summary())

    print("\n=== LMM: KDE_density ~ PCA1_grad3 + PCA2_grad5 + PCA3_grad5 ===")
    m2 = smf.mixedlm(
        "KDE_density ~ PCA1_grad3 + PCA2_grad5 + PCA3_grad5",
        data=df,
        groups=df["idno"],
        re_formula="1"
    ).fit(method="lbfgs", maxiter=500)
    print(m2.summary())

    print("\n=== LMM: KDE_density ~ pca_grad_dot_all_diff (dynamic change) ===")
    m3 = smf.mixedlm(
        "KDE_density ~ pca_grad_dot_all_diff",
        data=df,
        groups=df["idno"],
        re_formula="1"
    ).fit(method="lbfgs", maxiter=500)
    print(m3.summary())

    print("\n=== LMM: KDE_density ~ pca_grad_dot_all_lag1 (preceding coupling) ===")
    m4 = smf.mixedlm(
        "KDE_density ~ pca_grad_dot_all_lag1",
        data=df,
        groups=df["idno"],
        re_formula="1"
    ).fit(method="lbfgs", maxiter=500)
    print(m4.summary())


# ============================================================
# 7. Main
# ============================================================

def main():
    print("Loading data...")
    df = load_data()

    print("Adding z scores...")
    df, pca_cols, grad_cols = add_zscores(df)

    print("Adding coupling metrics...")
    df = add_coupling_metrics(df, pca_cols, grad_cols)

    print("Adding derivatives and lags...")
    df = add_derivatives_and_lags(df)

    print("Adding binary boundary labels...")
    df = add_binary_boundaries(df, quantile=0.9)

    print(f"Saving analysis ready file to: {OUT_PATH}")
    df.to_csv(OUT_PATH, index=False)

    print("Running example mixed models in Python for sanity check...")
    run_example_models(df)

    print("Done.")


if __name__ == "__main__":
    main()
