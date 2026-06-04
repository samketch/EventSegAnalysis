import os
import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

# ================================
# Paths
# ================================
GRADIENT_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords.csv"
BOUNDARY_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\all_videos_consensus_boundaries.csv"

OUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\Gradients_Boundary_Value"
os.makedirs(OUT_DIR, exist_ok=True)

gradient_col = "gradient_3"

# ================================
# Load data
# ================================
df = pd.read_csv(GRADIENT_CSV)
dfb = pd.read_csv(BOUNDARY_CSV)

df = df.dropna(subset=["Run_time"])
videos = df["VideoName"].unique()

boundary_values = []
within_values = []

# ================================
# Main loop
# ================================
for vid in videos:
    sub = df[df["VideoName"] == vid].sort_values("Run_time").copy()
    times = sub["Run_time"].to_numpy()
    gvals = sub[gradient_col].to_numpy()

    # get boundaries for this video
    vid_bounds = dfb[dfb["VideoName"] == vid]["Run_time"].to_numpy()

    if vid_bounds.size == 0:
        print(f"No boundaries found for {vid}, skipping.")
        continue

    # map boundaries to nearest indices
    bound_idx = []
    for b in vid_bounds:
        idx = int(np.argmin(np.abs(times - b)))
        if 0 <= idx < len(times):
            bound_idx.append(idx)

    bound_idx = np.unique(bound_idx)

    if bound_idx.size == 0:
        print(f"No valid boundary indices for {vid}, skipping.")
        continue

    # store boundary values
    for idx in bound_idx:
        boundary_values.append({
            "video": vid,
            "time": float(times[idx]),
            "value": float(gvals[idx])
        })

    # make within event mask
    mask = np.ones(len(times), dtype=bool)   # start with all
    mask[bound_idx] = False                  # remove boundary indices

    # extract within values
    for idx in np.where(mask)[0]:
        within_values.append({
            "video": vid,
            "time": float(times[idx]),
            "value": float(gvals[idx])
        })

# ================================
# Convert to DataFrames
# ================================
df_bound = pd.DataFrame(boundary_values)
df_within = pd.DataFrame(within_values)

df_bound.to_csv(os.path.join(OUT_DIR, "gradient3_boundary_values.csv"), index=False)
df_within.to_csv(os.path.join(OUT_DIR, "gradient3_within_values.csv"), index=False)

# ================================
# Statistical test
# ================================
boundary_arr = df_bound["value"].to_numpy()
within_arr = df_within["value"].to_numpy()

tval, pval = ttest_ind(boundary_arr, within_arr, equal_var=False)

print("\nBoundary vs Within test for Gradient 3")
print(f"Boundary mean: {np.mean(boundary_arr):.4f}")
print(f"Within mean:   {np.mean(within_arr):.4f}")
print(f"Difference:    {np.mean(boundary_arr) - np.mean(within_arr):.4f}")
print(f"t value:       {tval:.4f}")
print(f"p value:       {pval:.6f}")
print("\nCSV files saved in output directory.")
