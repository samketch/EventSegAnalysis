import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

DATA_PATH = "data/Interpolated_Gradient_PCA_KDE_timecourse.csv"
OUTCSV = "LMM_PCA_Gradient_interaction_FDR.csv"


def load_and_standardize():
    df = pd.read_csv(DATA_PATH)
    df["idno"] = df["idno"].astype(str)

    pca_cols = [f"PCA_{i}" for i in range(1, 6)]
    grad_cols = [f"gradient_{i}" for i in range(1, 6)]

    for col in pca_cols + grad_cols:
        df[col + "_z"] = (df[col] - df[col].mean()) / df[col].std(ddof=0)

    df["KDE_z"] = (df["KDE_density"] - df["KDE_density"].mean()) / df["KDE_density"].std(ddof=0)

    return df


def run_lmm_single(df, pc, grad):
    formula = f"KDE_z ~ {pc}_z + {grad}_z + {pc}_z:{grad}_z"

    model = smf.mixedlm(
        formula=formula,
        data=df,
        groups=df["idno"],
        re_formula="1"
    )

    res = model.fit(method="lbfgs", maxiter=500)

    term = f"{pc}_z:{grad}_z"

    beta = res.params.get(term, float("nan"))
    pval = res.pvalues.get(term, float("nan"))

    return beta, pval


def main():
    df = load_and_standardize()

    pcs = ["PCA_1", "PCA_2", "PCA_3"]
    grads = [f"gradient_{i}" for i in range(1, 6)]

    rows = []

    for pc in pcs:
        for grad in grads:
            beta, pval = run_lmm_single(df, pc, grad)
            rows.append({
                "PC": pc,
                "Gradient": grad,
                "Interaction_beta": beta,
                "p_value": pval
            })

    out = pd.DataFrame(rows)

    # FDR correction across all 15 tests
    pvals = out["p_value"].values
    reject, pvals_fdr, _, _ = multipletests(pvals, method="fdr_bh")

    out["p_fdr"] = pvals_fdr
    out["reject_fdr"] = reject

    # rounding
    out["Interaction_beta"] = out["Interaction_beta"].round(4)
    out["p_value"] = out["p_value"].round(4)
    out["p_fdr"] = out["p_fdr"].round(4)

    out.to_csv(OUTCSV, index=False)

    print("Saved interaction beta table with FDR to:", OUTCSV)


if __name__ == "__main__":
    main()
