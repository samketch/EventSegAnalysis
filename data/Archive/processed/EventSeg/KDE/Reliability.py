# ===============================================================
# KDE-Based Split-Half Reliability Across All Movies
# ===============================================================
# 1. Randomly split participants into halves (N_SPLITS times)
# 2. For each half, compute Gaussian-smoothed KDE per video
# 3. Concatenate across all videos into full time-series
# 4. Compute Pearson correlation between halves
# 5. Output mean r, SD, and Spearman–Brown correction
# ===============================================================

import os
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, pearsonr
import random

# ---------------------------
# CONFIG
# ---------------------------
INPUT_FILE = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\EventSeg\master_data.csv"
OUTPUT_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\EventSeg\KDE\KDE_Results\Split-Half"
KERNEL_SD = 2.5      # Gaussian kernel width (seconds)
DT = 1.0             # Sampling resolution (seconds)
N_SPLITS = 100       # Number of random splits

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# LOAD DATA
# ---------------------------
df = pd.read_csv(INPUT_FILE)
df = df[['ParticipantID', 'VideoName', 'BoundaryTime(s)']].dropna()

participants = df['ParticipantID'].unique()
videos = df['VideoName'].unique()

# ---------------------------
# HELPER: compute KDE on fixed grid
# ---------------------------
def compute_kde(times, grid, kernel_sd=KERNEL_SD):
    """Compute Gaussian KDE normalized to integrate to 1."""
    if len(times) < 2 or np.std(times) == 0:
        return np.zeros_like(grid)
    bw = kernel_sd / np.std(times, ddof=1)
    kde = gaussian_kde(times, bw_method=bw)
    y = kde(grid)
    return y / np.trapz(y, grid)

# ---------------------------
# PREP TIME GRID PER VIDEO
# ---------------------------
video_grids = {}
for v in videos:
    t_max = df.loc[df["VideoName"] == v, "BoundaryTime(s)"].max()
    video_grids[v] = np.arange(0, t_max, DT)

# ---------------------------
# SPLIT-HALF RELIABILITY
# ---------------------------
split_rs = []

for i in range(N_SPLITS):
    random.shuffle(participants)
    half1 = participants[:len(participants)//2]
    half2 = participants[len(participants)//2:]

    kde1_all = []
    kde2_all = []

    for v in videos:
        grid = video_grids[v]
        sub = df[df["VideoName"] == v]

        times1 = sub.loc[sub["ParticipantID"].isin(half1), "BoundaryTime(s)"].values
        times2 = sub.loc[sub["ParticipantID"].isin(half2), "BoundaryTime(s)"].values

        kde1 = compute_kde(times1, grid)
        kde2 = compute_kde(times2, grid)

        # concatenate across videos
        kde1_all.extend(kde1)
        kde2_all.extend(kde2)

    kde1_all = np.array(kde1_all)
    kde2_all = np.array(kde2_all)

    if np.std(kde1_all) > 0 and np.std(kde2_all) > 0:
        r, _ = pearsonr(kde1_all, kde2_all)
        split_rs.append(r)
    else:
        split_rs.append(np.nan)

# ---------------------------
# OUTPUT SUMMARY + CSV
# ---------------------------
split_rs = np.array(split_rs)
valid_rs = split_rs[~np.isnan(split_rs)]

mean_r = np.mean(valid_rs)
std_r = np.std(valid_rs)
spearman_brown = (2 * mean_r) / (1 + mean_r) if mean_r < 1 else 1.0

summary_df = pd.DataFrame({
    "Mean_r": [mean_r],
    "SD_r": [std_r],
    "SpearmanBrown": [spearman_brown],
    "N_Splits": [N_SPLITS],
    "N_Participants": [len(participants)],
    "N_Videos": [len(videos)],
    "Kernel_SD": [KERNEL_SD],
    "Resolution": [DT]
})

csv_all = os.path.join(OUTPUT_DIR, "split_half_KDE_r_values.csv")
csv_summary = os.path.join(OUTPUT_DIR, "split_half_KDE_summary.csv")

pd.DataFrame({"Iteration": range(1, N_SPLITS + 1), "r": split_rs}).to_csv(csv_all, index=False)
summary_df.to_csv(csv_summary, index=False)

print("\n=== KDE-BASED SPLIT-HALF RELIABILITY ===")
print(f"Participants: {len(participants)} across {len(videos)} movies")
print(f"Iterations: {N_SPLITS}")
print(f"Mean split-half r: {mean_r:.3f} ± {std_r:.2f}")
print(f"Spearman–Brown corrected reliability: {spearman_brown:.3f}")
print(f"\n✅ Results saved to:\n  {csv_all}\n  {csv_summary}")
print("===========================================")
