import pandas as pd
import numpy as np
import os

# ===============================================
# Paths
# ===============================================

merged_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\merged_output.csv"
kde_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\all_videos_KDE_Timeseries.csv"
out_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Interpolated_Gradient_PCA_KDE_timecourse.csv"

# ===============================================
# Load data
# ===============================================

df = pd.read_csv(merged_path)
df_kde = pd.read_csv(kde_path)

df["VideoName"] = df["VideoName"].str.strip()
df_kde["VideoName"] = df_kde["VideoName"].str.strip()

pca_cols = [c for c in df.columns if c.startswith("PCA_")]
grad_cols = [c for c in df.columns if c.startswith("gradient_")]

# ===============================================
# Container for results
# ===============================================

all_rows = []

# ===============================================
# Loop: participant × video
# ===============================================

for (pid, vid), group in df.groupby(["idno", "VideoName"]):

    group = group.sort_values("Run_time")

    # Ensure numeric PCA and gradient cols
    group[pca_cols] = group[pca_cols].apply(pd.to_numeric, errors="coerce")
    group[grad_cols] = group[grad_cols].apply(pd.to_numeric, errors="coerce")

    first_probe = group["Run_time"].min()
    probe_times = group["Run_time"].values
    max_time = probe_times.max()

    t_new = np.arange(first_probe, max_time + 1, 1)

    pca_interp = {}
    for col in pca_cols:
        pca_interp[col] = np.interp(t_new, probe_times, group[col].values)

    grad_interp = {}
    for col in grad_cols:
        grad_interp[col] = np.interp(t_new, probe_times, group[col].values)

    kde_sub = df_kde[df_kde["VideoName"] == vid].sort_values("Run_time")
    kde_interp = np.interp(
        t_new,
        kde_sub["Run_time"].values,
        kde_sub["BoundaryDensity"].values
    )

    for i, t in enumerate(t_new):
        row = {
            "idno": pid,
            "VideoName": vid,
            "Time": t,
            "KDE_density": kde_interp[i]
        }
        for col in pca_cols:
            row[col] = pca_interp[col][i]
        for col in grad_cols:
            row[col] = grad_interp[col][i]
        all_rows.append(row)

# ===============================================
# Save output
# ===============================================

out_df = pd.DataFrame(all_rows)
out_df = out_df.sort_values(["VideoName", "idno", "Time"]).reset_index(drop=True)

out_df.to_csv(out_path, index=False)
print("Saved trimmed interpolated PCA × KDE × Gradient timecourse to:", out_path)
