import pandas as pd
import statsmodels.formula.api as smf

DATA_PATH = "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\merged_output.csv"
OUTCSV = "LMM_allGradients_within_between.csv"


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["idno"] = df["idno"].astype(str)
    df["BoundaryClass"] = df["BoundaryClass"].astype("category")
    return df


def run_lmm(df, gradient):
    formula = f"{gradient} ~ C(BoundaryClass)"

    model = smf.mixedlm(
        formula=formula,
        data=df,
        groups=df["idno"],
        re_formula="1"
    )

    result = model.fit(method="lbfgs", maxiter=500)

    out = pd.DataFrame({
        "gradient": gradient,
        "term": result.params.index,
        "coef": result.params.values,
        "std_err": result.bse.values,
        "p_value": result.pvalues.values
    })

    return out


def main():
    df = load_data()

    gradients = [f"gradient_{i}" for i in range(1, 6)]

    all_results = []

    for g in gradients:
        res = run_lmm(df, g)
        all_results.append(res)

    out = pd.concat(all_results, ignore_index=True)
    out.to_csv(OUTCSV, index=False)

    print("Saved results to:", OUTCSV)


if __name__ == "__main__":
    main()
