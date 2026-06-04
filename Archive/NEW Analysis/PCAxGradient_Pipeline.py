import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

DATA_PATH = "data/Interpolated_Gradient_PCA_KDE_timecourse.csv"
OUTCSV = "LMM_full_interaction_results.csv"
OUT_BETAS = "Interaction_betas_full_grid.csv"


def load_and_standardize():
    df = pd.read_csv(DATA_PATH)
    df["idno"] = df["idno"].astype(str)

    pca_cols = [f"PCA_{i}" for i in range(1, 6)]
    grad_cols = [f"gradient_{i}" for i in range(1, 6)]

    for col in pca_cols + grad_cols:
        df[col + "_z"] = (df[col] - df[col].mean()) / df[col].std(ddof=0)

    df["KDE_z"] = (df["KDE_density"] - df["KDE_density"].mean()) / df["KDE_density"].std(ddof=0)

    return df


def build_formula():
    pcas = ["PCA_1_z", "PCA_2_z", "PCA_3_z"]
    grads = [f"gradient_{i}_z" for i in range(1, 6)]

    pc_terms = " + ".join(pcas)
    grad_terms = " + ".join(grads)

    interactions = " + ".join([f"{p}:{g}" for p in pcas for g in grads])

    formula = f"KDE_z ~ {pc_terms} + {grad_terms} + {interactions}"

    return formula


def run_lmm(formula, df):
    model = smf.mixedlm(
        formula=formula,
        data=df,
        groups=df["idno"],
        re_formula="1"
    )
    res = model.fit(method="lbfgs", maxiter=500)

    out = pd.DataFrame({
        "term": res.params.index,
        "coef": res.params.values,
        "std_err": res.bse.values,
        "p_value": res.pvalues.values
    })

    return out


def extract_interaction_betas(df_results):
    pcas = ["PCA_1_z", "PCA_2_z", "PCA_3_z"]
    grads = [f"gradient_{i}_z" for i in range(1, 6)]

    rows = []

    for p in pcas:
        for g in grads:
            term = f"{p}:{g}"
            if term in df_results["term"].values:
                beta = df_results.loc[df_results["term"] == term, "coef"].values[0]
            else:
                beta = float("nan")

            rows.append({
                "PC": p,
                "Gradient": g,
                "Interaction_beta": beta
            })

    return pd.DataFrame(rows)


def main():
    df = load_and_standardize()

    formula = build_formula()
    results = run_lmm(formula, df)
    results.to_csv(OUTCSV, index=False)

    beta_table = extract_interaction_betas(results)
    beta_table.to_csv(OUT_BETAS, index=False)

    print("Saved:")
    print(" ", OUTCSV)
    print(" ", OUT_BETAS)


if __name__ == "__main__":
    main()
