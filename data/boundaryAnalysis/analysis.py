import os
import glob
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr, zscore


# ============================================================
# Paths
# ============================================================

MASTER_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\boundaryAnalysis\master_data.csv"

COMP_DIR = r"C:\Users\Sam\Documents\GitHub\Event-Segmentation-Battery\Tasks\comp_file"

OUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\boundaryAnalysis"
PLOT_DIR = os.path.join(OUT_DIR, "zacks_comp_by_video")
os.makedirs(PLOT_DIR, exist_ok=True)


# ============================================================
# Load boundary data
# ============================================================

DF1 = pd.read_csv(MASTER_CSV)

DF1.columns = DF1.columns.str.strip()

DF1["idno"] = DF1["idno"].astype(str).str.zfill(3)


# ============================================================
# Helper functions
# ============================================================

def parse_presses(presses):
    """
    Convert spacePresses into a clean list of numeric press times.
    Handles lists, strings, single floats, empty cells, and NaNs.
    """

    # Already a list/array
    # Important: this must come before pd.isna()
    if isinstance(presses, (list, tuple, np.ndarray)):
        clean_presses = []

        for p in presses:
            if pd.notna(p):
                clean_presses.append(float(p))

        return clean_presses

    # Empty / NaN single value
    if pd.isna(presses):
        return []

    # Single numeric value
    if isinstance(presses, (int, float, np.integer, np.floating)):
        return [float(presses)]

    # String representation, e.g., "[1.2, 3.4, 5.6]"
    if isinstance(presses, str):
        presses = presses.strip()

        if presses == "" or presses.lower() == "nan":
            return []

        try:
            parsed = ast.literal_eval(presses)

            if isinstance(parsed, (list, tuple, np.ndarray)):
                return [float(p) for p in parsed if pd.notna(p)]

            if isinstance(parsed, (int, float, np.integer, np.floating)):
                return [float(parsed)]

        except Exception:
            try:
                return [
                    float(p.strip())
                    for p in presses.split(",")
                    if p.strip() != ""
                ]
            except Exception:
                return []

    return []

def combine_space_presses(series):
    """
    Combine all spacePresses entries across rows for the same participant/video.
    This preserves cases where different rows contain different keypresses.
    """

    all_presses = []

    for presses in series:
        all_presses.extend(parse_presses(presses))

    # Sort and remove exact duplicate press times
    all_presses = sorted(set(all_presses))

    return all_presses


def presses_to_vector(presses, video_length):
    """
    Convert participant keypress times to a 1-second binary vector.
    """

    presses = parse_presses(presses)

    vec = np.zeros(video_length)

    for p in presses:
        idx = int(round(p))

        if 0 <= idx < video_length:
            vec[idx] = 1

    return vec


def safe_pearsonr(x, y):
    """
    Avoid crashes when one vector is constant.
    """

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan

    r, _ = pearsonr(x, y)
    return r


def zacks_segmentation_agreement(participant_vec, normative_curve):
    """
    Zacks-style segmentation agreement:
    observed correlation with the leave-one-out norm,
    rescaled by max/min possible correlation given the participant's
    number of boundaries.
    """

    n_boundaries = int(participant_vec.sum())

    if n_boundaries == 0:
        return np.nan

    r_obs = safe_pearsonr(participant_vec, normative_curve)

    if np.isnan(r_obs):
        return np.nan

    # Best possible vector: put participant's 1s at highest norm locations
    max_vec = np.zeros_like(participant_vec)
    max_idxs = np.argsort(normative_curve)[-n_boundaries:]
    max_vec[max_idxs] = 1
    r_max = safe_pearsonr(max_vec, normative_curve)

    # Worst possible vector: put participant's 1s at lowest norm locations
    min_vec = np.zeros_like(participant_vec)
    min_idxs = np.argsort(normative_curve)[:n_boundaries]
    min_vec[min_idxs] = 1
    r_min = safe_pearsonr(min_vec, normative_curve)

    if np.isnan(r_max) or np.isnan(r_min) or r_max == r_min:
        return np.nan

    return (r_obs - r_min) / (r_max - r_min)


# ============================================================
# Load comprehension scores
# ============================================================

comp_files = glob.glob(os.path.join(COMP_DIR, "*_comp_output.csv"))

comp_dfs = []

for file in comp_files:
    temp = pd.read_csv(file)

    temp.columns = temp.columns.str.strip()

    temp["idno"] = temp["idno"].astype(str).str.zfill(3)
    temp["correctness"] = temp["correctness"].astype(str).str.strip().str.lower()

    score_temp = (
        temp
        .groupby(["idno", "videoname"], as_index=False)
        .agg(comp_score=("correctness", lambda x: (x == "correct").sum()))
    )

    comp_dfs.append(score_temp)

comp_scores = pd.concat(comp_dfs, ignore_index=True)

# If a participant has multiple comp files for the same video, add them together
comp_scores = (
    comp_scores
    .groupby(["idno", "videoname"], as_index=False)
    .agg(comp_score=("comp_score", "sum"))
)

comp_scores = comp_scores.rename(columns={"videoname": "VideoName"})


# ============================================================
# Merge comprehension scores into boundary dataframe
# ============================================================

DF1 = DF1.merge(
    comp_scores,
    on=["idno", "VideoName"],
    how="left"
)

print(DF1[["idno", "VideoName", "comp_score"]].head())
print("Missing comp scores before combining presses:", DF1["comp_score"].isna().sum())


# ============================================================
# Combine rows to participant-video level by preserving all presses
# ============================================================

DF1_combined = (
    DF1
    .groupby(["idno", "VideoName"], as_index=False)
    .agg(
        spacePresses=("spacePresses", combine_space_presses),
        comp_score=("comp_score", "first")
    )
)

DF1 = DF1_combined.copy()

print("\nRows after combining presses to participant-video level:", len(DF1))

dup_check = (
    DF1
    .groupby(["idno", "VideoName"])
    .size()
    .reset_index(name="n_rows")
)

print("\nRemaining duplicate participant-video rows:")
print(dup_check[dup_check["n_rows"] > 1])

print("\nMissing comp scores after combining presses:", DF1["comp_score"].isna().sum())

DF1["n_presses"] = DF1["spacePresses"].apply(len)

print("\nPress count summary:")
print(DF1["n_presses"].describe())

print("\nRows with zero presses:")
print(DF1[DF1["n_presses"] == 0][["idno", "VideoName", "n_presses", "comp_score"]])


# ============================================================
# Video lengths
# ============================================================

length_dict = {}

for video in DF1["VideoName"].unique():
    if video in ["500Days.mp4", "lms.mp4", "c4.mp4"]:
        video_duration = 11 * 60
    else:
        video_duration = 6 * 60

    length_dict[video] = video_duration


# ============================================================
# Convert combined presses to vectors
# ============================================================

DF1["boundary_vec"] = DF1.apply(
    lambda row: presses_to_vector(
        row["spacePresses"],
        int(length_dict[row["VideoName"]])
    ),
    axis=1
)


# ============================================================
# Compute leave-one-out Zacks-style agreement
# ============================================================

DF1 = DF1.reset_index(drop=True)

zacks_scores = np.full(len(DF1), np.nan)

for video, group in DF1.groupby("VideoName"):

    idxs = group.index.tolist()

    print(f"\n{video} n = {len(idxs)}")

    if len(idxs) < 2:
        continue

    for i in idxs:
        participant_vec = DF1.loc[i, "boundary_vec"]

        other_idxs = [j for j in idxs if j != i]

        others = np.stack(DF1.loc[other_idxs, "boundary_vec"].values)

        normative_curve = others.mean(axis=0)

        zacks_scores[i] = zacks_segmentation_agreement(
            participant_vec,
            normative_curve
        )

DF1["zacks_segmentation_agreement"] = zacks_scores


# ============================================================
# Confirm one Zacks score per participant-video
# ============================================================

check = (
    DF1
    .dropna(subset=["zacks_segmentation_agreement", "comp_score"])
    .groupby(["idno", "VideoName"])["zacks_segmentation_agreement"]
    .nunique()
    .reset_index(name="n_unique_zacks")
)

print("\nParticipant-video rows with more than one Zacks score:")
print(check[check["n_unique_zacks"] > 1])


# ============================================================
# Keep valid rows for correlation
# ============================================================

df_v = (
    DF1
    .dropna(subset=["zacks_segmentation_agreement", "comp_score"])
    .copy()
)

print("\nValid rows for correlation:", len(df_v))


# ============================================================
# Save participant-video scores
# ============================================================

participant_scores = df_v[
    [
        "idno",
        "VideoName",
        "n_presses",
        "zacks_segmentation_agreement",
        "comp_score"
    ]
].copy()

participant_scores.to_csv(
    os.path.join(PLOT_DIR, "participant_video_zacks_comp_scores.csv"),
    index=False
)


# ============================================================
# Combined correlation
# ============================================================

if len(df_v) >= 3 and df_v["zacks_segmentation_agreement"].nunique() >= 2 and df_v["comp_score"].nunique() >= 2:

    df_v["zacks_z"] = zscore(df_v["zacks_segmentation_agreement"], nan_policy="omit")
    df_v["comp_z"] = zscore(df_v["comp_score"], nan_policy="omit")

    r_p, p_p = pearsonr(df_v["zacks_z"], df_v["comp_z"])
    r_s, p_s = spearmanr(df_v["zacks_z"], df_v["comp_z"])

    print("\nCOMBINED")
    print(f"Pearson r = {r_p:.3f}, p = {p_p:.4f}")
    print(f"Spearman rho = {r_s:.3f}, p = {p_s:.4f}")

    x = df_v["zacks_segmentation_agreement"].astype(float)
    y = df_v["comp_score"].astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept

    plt.figure(figsize=(7, 5))
    plt.scatter(x, y, alpha=0.7)
    plt.plot(x_line, y_line)

    plt.xlabel("Zacks Segmentation Agreement")
    plt.ylabel("Comprehension Score")
    plt.title("Segmentation Agreement and Comprehension: Combined")

    plt.text(
        0.05,
        0.95,
        f"Pearson r = {r_p:.3f}, p = {p_p:.4f}\nSpearman rho = {r_s:.3f}, p = {p_s:.4f}",
        transform=plt.gca().transAxes,
        verticalalignment="top"
    )

    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOT_DIR, "combined_zacks_comp_scatter.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()

else:
    print("\nSkipping combined correlation: not enough variation or not enough valid rows.")


# ============================================================
# Per-video correlations
# ============================================================

video_results = []

for video, df_video in df_v.groupby("VideoName"):

    df_video = df_video.copy()

    print(f"\n{video}")
    print("n =", len(df_video))
    print("Unique Zacks scores:", df_video["zacks_segmentation_agreement"].nunique())
    print("Unique comp scores:", df_video["comp_score"].nunique())

    if len(df_video) < 3:
        print("Skipping: fewer than 3 valid observations")
        continue

    if df_video["zacks_segmentation_agreement"].nunique() < 2:
        print("Skipping: Zacks agreement is constant")
        continue

    if df_video["comp_score"].nunique() < 2:
        print("Skipping: comprehension score is constant")
        continue

    df_video["zacks_z"] = zscore(
        df_video["zacks_segmentation_agreement"],
        nan_policy="omit"
    )

    df_video["comp_z"] = zscore(
        df_video["comp_score"],
        nan_policy="omit"
    )

    r_p, p_p = pearsonr(df_video["zacks_z"], df_video["comp_z"])
    r_s, p_s = spearmanr(df_video["zacks_z"], df_video["comp_z"])

    print(f"Pearson r = {r_p:.3f}, p = {p_p:.4f}")
    print(f"Spearman rho = {r_s:.3f}, p = {p_s:.4f}")

    video_results.append({
        "VideoName": video,
        "n": len(df_video),
        "pearson_r": r_p,
        "pearson_p": p_p,
        "spearman_rho": r_s,
        "spearman_p": p_s,
        "unique_zacks_scores": df_video["zacks_segmentation_agreement"].nunique(),
        "unique_comp_scores": df_video["comp_score"].nunique()
    })

    x = df_video["zacks_segmentation_agreement"].astype(float)
    y = df_video["comp_score"].astype(float)

    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept

    plt.figure(figsize=(7, 5))
    plt.scatter(x, y, alpha=0.7)
    plt.plot(x_line, y_line)

    plt.xlabel("Zacks Segmentation Agreement")
    plt.ylabel("Comprehension Score")
    plt.title(f"Segmentation Agreement and Comprehension: {video}")

    plt.text(
        0.05,
        0.95,
        f"Pearson r = {r_p:.3f}, p = {p_p:.4f}\nSpearman rho = {r_s:.3f}, p = {p_s:.4f}",
        transform=plt.gca().transAxes,
        verticalalignment="top"
    )

    plt.tight_layout()

    safe_video_name = (
        video
        .replace(".mp4", "")
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )

    plt.savefig(
        os.path.join(PLOT_DIR, f"{safe_video_name}_zacks_comp_scatter.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()


# ============================================================
# Save per-video correlation table
# ============================================================

video_results_df = pd.DataFrame(video_results)

video_results_df.to_csv(
    os.path.join(PLOT_DIR, "zacks_comp_correlations_by_video.csv"),
    index=False
)

print("\nSaved outputs to:")
print(PLOT_DIR)