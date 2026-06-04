# ===============================================================
# KDE-Based Split-Half Reliability (Aligned with Main KDE Logic)
# ===============================================================
# 1. Remove double taps within dedup_window
# 2. Randomly split participants N_SPLITS times
# 3. Compute KDE (σ = kernel_sd) per half for each video
# 4. Concatenate across all videos
# 5. Compute Pearson r and Spearman–Brown corrected reliability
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

dedup_window = 0.5       # Double-tap removal window (s)
kernel_sd = 2.5          # Gaussian kernel width (σ)
percentile_cutoff = 90   # Top X% of boundary density (for KDE shape)
grid_res = 1.0           # Time resolution (s)
N_SPLITS = 100           # Number of random splits

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------
# LOAD AND DEDUP DATA
# ---------------------------
df = pd.read_csv(INPUT_FILE)
df = df[['ParticipantID', 'VideoName', 'BoundaryTime(s)']].dropna()

# Remove double taps within dedup_window per participant/video
dedup_rows = []
for (pid, vid), grp in df.groupby(["ParticipantID", "VideoName"]):
    t = np.sort(grp["BoundaryTime(s)"].values)
    if t.size == 0:
        continue
    kept = [t[0]]
    for x in t[1:]:
        if x - kept[-1] >= dedup_window:
            kept.append(x)
    for x in kept:
        dedup_rows.append({"ParticipantID": pid, "VideoName": vid, "Time": x})
df_clean = pd.DataFrame(dedup_rows)

participants = df_clean['ParticipantID'].unique()
videos = df_clean['VideoName'].unique()

# ---------------------------
# KDE FUNCTION
# ---------------------------
def compute_kde(times, grid, sigma=kernel_sd):
    """Compute normalized Gaussian KDE on specified grid."""
    if len(times) < 2 or np.std(times) == 0:
        return np.zeros_like(grid)
    bw = sigma / np.std(times, ddof=1)
    kde = gaussian_kde(times, bw_method=bw)
    y = kde(grid)
    return y / np.trapz(y, grid)

# ---------------------------
# PREP TIME GRID PER VIDEO
# ---------------------------
video_grids = {}
for v in videos:
    v_df = df_clean[df_clean["VideoName"] == v]
    t_max = v_df["Time"].max()
    grid = np.arange(0, t_max + grid_res, grid_res)
    video_grids[v] = grid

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
        sub = df_clean[df_clean["VideoName"] == v]

        times1 = sub.loc[sub["ParticipantID"].isin(half1), "Time"].values
        times2 = sub.loc[sub["ParticipantID"].isin(half2), "Time"].values

        kde1 = compute_kde(times1, grid)
        kde2 = compute_kde(times2, grid)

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
# SUMMARY + SAVE RESULTS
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
    "Kernel_SD": [kernel_sd],
    "Dedup_Window": [dedup_window],
    "Grid_Resolution": [grid_res],
    "Percentile_Cutoff": [percentile_cutoff]
})

csv_all = os.path.join(OUTPUT_DIR, "split_half_KDE_r_values.csv")
csv_summary = os.path.join(OUTPUT_DIR, "split_half_KDE_summary.csv")

pd.DataFrame({"Iteration": range(1, N_SPLITS + 1), "r": split_rs}).to_csv(csv_all, index=False)
summary_df.to_csv(csv_summary, index=False)

print("\n=== KDE-BASED SPLIT-HALF RELIABILITY (Exact KDE Logic) ===")
print(f"Participants: {len(participants)} across {len(videos)} movies")
print(f"Iterations: {N_SPLITS}")
print(f"Mean split-half r: {mean_r:.3f} ± {std_r:.2f}")
print(f"Spearman–Brown corrected reliability: {spearman_brown:.3f}")
print(f"\n✅ Results saved to:\n  {csv_all}\n  {csv_summary}")
print("===========================================================")
