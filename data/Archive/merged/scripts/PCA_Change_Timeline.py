# =====================================================================
# Label_PCA_Transitions_WithinAcross_10s_Clean.py
# =====================================================================
# Computes PCA changes between consecutive 10 s samples and labels
# each transition as within-event (1) or across-event (0) based on
# consensus boundaries.
# =====================================================================

import os
import re
import pandas as pd
import numpy as np

# ---------------- CONFIG ----------------
PCA_FILE = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\merged\Master_Timecourse_All.csv"
BOUNDARY_FILE = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\EventSeg\KDE\KDE_Results\all_videos_consensus_boundaries.csv"
OUTPUT_CSV = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\merged\PCA_withinAcross_transitions_10s_clean.csv"

CROSS_WINDOW = 5.0   # seconds tolerance for a boundary lying between two samples
IGNORE_FIRST_SEC = 60

# ---------------------------------------------------------------
def read_boundaries(boundary_csv):
    b = pd.read_csv(boundary_csv)
    name_col = [c for c in b.columns if any(k in c.lower() for k in ["video", "task", "movie", "file"])][0]
    time_col = [c for c in b.columns if any(k in c.lower() for k in ["time", "sec", "boundary"])][0]
    out = b[[name_col, time_col]].copy()
    out.columns = ["Video", "boundary_sec"]
    out["Video"] = out["Video"].astype(str).apply(lambda s: os.path.splitext(os.path.basename(s))[0])
    out["boundary_sec"] = pd.to_numeric(out["boundary_sec"], errors="coerce")
    out = out.dropna(subset=["boundary_sec"])
    return out.sort_values(["Video", "boundary_sec"])

# ---------------------------------------------------------------
def label_transitions_10s(pca_df, boundaries, cross_window=5.0):
    times = pca_df["Run_time"].to_numpy()
    labels = np.ones(len(times) - 1, dtype=int)  # default within

    for i in range(len(times) - 1):
        start_t, end_t = times[i], times[i + 1]
        if np.any((boundaries >= start_t - cross_window) & (boundaries <= end_t + cross_window)):
            labels[i] = 0

    # Compute PCA changes between consecutive samples
    delta_df = pca_df.diff().iloc[1:, :].reset_index(drop=True)
    delta_df = delta_df.drop(columns=["Run_time"], errors="ignore")  # remove leftover time column

    # Rename PCA columns as "Delta_Mean_PCA_X"
    delta_df = delta_df.rename(columns={col: f"Delta_{col}" for col in delta_df.columns if col.startswith("Mean_PCA_")})

    # Add start/end times and labels
    delta_df.insert(0, "Run_time_start", times[:-1])
    delta_df.insert(1, "Run_time_end", times[1:])
    delta_df["Within_or_Across"] = labels

    return delta_df

# ---------------------------------------------------------------
def main():
    print("Loading PCA timecourses...")
    df = pd.read_csv(PCA_FILE)
    if "Task_name" in df.columns:
        df.rename(columns={"Task_name": "VideoName"}, inplace=True)

    pca_cols = [c for c in df.columns if c.startswith("Mean_PCA_")]
    if not pca_cols:
        raise RuntimeError("No Mean_PCA_ columns found in PCA file.")

    print("Loading boundaries...")
    boundaries = read_boundaries(BOUNDARY_FILE)
    videos = df["VideoName"].unique()
    all_labeled = []

    global_within = 0
    global_across = 0

    for vid in videos:
        sub = df[df["VideoName"].str.lower() == vid.lower()].copy()
        ignore_start = 75 if any(k in vid.lower() for k in ["lms", "c4", "summer"]) else IGNORE_FIRST_SEC
        sub = sub[sub["Run_time"] >= ignore_start].reset_index(drop=True)

        vid_clean = os.path.splitext(vid.lower().strip())[0]
        boundaries["Video_clean"] = (
            boundaries["Video"]
            .astype(str)
            .str.lower()
            .str.replace(".mp4", "", regex=False)
            .str.strip()
        )

        bsecs = boundaries.loc[boundaries["Video_clean"] == vid_clean, "boundary_sec"].to_numpy(dtype=float)
        if len(bsecs) == 0:
            candidates = boundaries[boundaries["Video"].str.lower().str.contains(re.escape(vid.lower()))]
            bsecs = candidates["boundary_sec"].to_numpy(dtype=float)
        if len(bsecs) == 0:
            print(f"⚠️ No boundaries found for {vid}, skipping.")
            continue

        labeled = label_transitions_10s(sub[["Run_time"] + pca_cols], bsecs, CROSS_WINDOW)
        labeled["VideoName"] = vid
        all_labeled.append(labeled)

        # --- print per-video summary ---
        n_within = int((labeled["Within_or_Across"] == 1).sum())
        n_across = int((labeled["Within_or_Across"] == 0).sum())
        global_within += n_within
        global_across += n_across
        print(f"Video: {vid}")
        print(f"   Within-event transitions: {n_within}")
        print(f"   Across-event transitions: {n_across}\n")

    if not all_labeled:
        raise RuntimeError("No videos labeled successfully.")

    out_df = pd.concat(all_labeled, ignore_index=True)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print("--------------------------------------------------")
    print(f"✅ Saved labeled transition data to:\n{OUTPUT_CSV}")
    print(f"Total transitions: {len(out_df):,}")
    print(f"Overall within-event transitions: {global_within:,}")
    print(f"Overall across-event transitions: {global_across:,}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    main()
