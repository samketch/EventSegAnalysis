# ==============================================================
# ThoughtBoundaries_from_DominantPCA.py
# ==============================================================
# For each video:
#   1) Z-score each Mean_PCA_k across time
#   2) At each timepoint, pick the dominant PCA (argmax of |z| by default)
#   3) Mark a thought boundary when the dominant label changes from t-1 to t
#   4) Save per-timepoint results
# ==============================================================

import os
import numpy as np
import pandas as pd

# ---------------- CONFIG ----------------
PCA_FILE   = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\merged\Master_Timecourse_All.csv"
OUTPUT_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA\Thought_Boundaries"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "ThoughtBoundaries_DominantPCA.csv")

# How to define dominance: "abs" uses largest absolute z, "signed" uses largest positive z
DOMINANCE_MODE = "abs"   # "abs" or "signed"

# Optional: skip early seconds to match other analyses
SKIP_SECONDS_BY_VIDEO = {
    "movie task-lms": 75,
    "movie task-c4": 75,
    "movie task-summer": 75,
}
DEFAULT_SKIP = 60

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- HELPERS ----------------
def find_time_col(df):
    for c in ["Run_time", "Time_rounded", "Time", "t", "sec"]:
        if c in df.columns:
            return c
    raise ValueError("No time column found. Expected one of Run_time, Time_rounded, Time, t, sec.")

def find_video_col(df):
    for c in ["VideoName", "Task_name", "Video", "Movie", "Stimulus"]:
        if c in df.columns:
            return c
    raise ValueError("No video name column found. Expected VideoName or similar.")

def get_pca_cols(df):
    cols = [c for c in df.columns if c.lower().startswith("mean_pca")]
    if not cols:
        raise ValueError("No Mean_PCA_* columns found.")
    return cols

def zscore_per_video(sub, cols):
    zsub = sub.copy()
    for c in cols:
        x = pd.to_numeric(zsub[c], errors="coerce")
        mu = np.nanmean(x)
        sd = np.nanstd(x)
        if not np.isfinite(sd) or sd == 0:
            z = np.full_like(x, np.nan, dtype=float)
        else:
            z = (x - mu) / sd
        zsub[c + "_z"] = z
    return zsub

def dominant_labels(zmat, mode="abs"):
    # zmat: shape (T, K)
    if mode == "abs":
        idx = np.nanargmax(np.abs(zmat), axis=1)
        top_vals = np.take_along_axis(np.abs(zmat), idx[:, None], axis=1).ravel()
    else:
        idx = np.nanargmax(zmat, axis=1)
        top_vals = np.take_along_axis(zmat, idx[:, None], axis=1).ravel()
    # also compute margin between top1 and top2 as a confidence metric
    sorted_vals = -np.sort(-np.abs(zmat), axis=1) if mode == "abs" else -np.sort(-zmat, axis=1)
    top2 = sorted_vals[:, 1] if zmat.shape[1] >= 2 else np.full(zmat.shape[0], np.nan)
    margin = top_vals - top2
    return idx, top_vals, margin

# ---------------- MAIN ----------------
def main():
    df = pd.read_csv(PCA_FILE)
    time_col  = find_time_col(df)
    video_col = find_video_col(df)
    pca_cols  = get_pca_cols(df)

    # normalize video names for skip logic
    def skip_for(name):
        key = str(name).lower().strip()
        for k, v in SKIP_SECONDS_BY_VIDEO.items():
            if k in key:
                return v
        return DEFAULT_SKIP

    out_rows = []

    for vid, sub in df.groupby(video_col):
        sub = sub.sort_values(time_col).reset_index(drop=True)

        # optional start trim
        trim = skip_for(vid)
        if time_col in sub:
            sub = sub[pd.to_numeric(sub[time_col], errors="coerce") >= trim].reset_index(drop=True)

        if len(sub) < 2:
            continue

        # z-score PCA columns per video
        zsub = zscore_per_video(sub, pca_cols)
        z_cols = [c + "_z" for c in pca_cols]

        Z = zsub[z_cols].to_numpy(dtype=float)  # T x K
        # guard against rows that are all NaN
        valid_mask = ~np.all(~np.isfinite(Z), axis=1)
        Z[~valid_mask] = 0.0  # replace invalid rows with zeros to keep indexing stable

        dom_idx, dom_val, dom_margin = dominant_labels(Z, mode=DOMINANCE_MODE)

        # boundary when dominant label changes from previous timepoint
        switch = np.zeros(len(dom_idx), dtype=int)
        switch[1:] = (dom_idx[1:] != dom_idx[:-1]).astype(int)

        # simple boundary strength:
        # combine change in dominant label with change magnitude in the PCA vector
        # magnitude as Euclidean distance in z space
        diffs = np.linalg.norm(np.diff(Z, axis=0), axis=1)
        diffs = np.insert(diffs, 0, np.nan)  # align to same length

        # pack rows
        for t in range(len(zsub)):
            out_rows.append({
                "Video": vid,
                "Run_time": zsub.loc[t, time_col],
                "DominantPCA": pca_cols[dom_idx[t]],          # original PCA name
                "DominantZ": float(dom_val[t]),
                "DominanceMargin": float(dom_margin[t]) if np.isfinite(dom_margin[t]) else np.nan,
                "Switch": int(switch[t]),                     # 1 if thought boundary at this timepoint
                "DeltaZ_Euclid": float(diffs[t]) if np.isfinite(diffs[t]) else np.nan
            })

    out = pd.DataFrame(out_rows)
    out = out.sort_values(["Video", "Run_time"], kind="mergesort").reset_index(drop=True)
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"✅ Saved thought boundaries to:\n{OUTPUT_CSV}")
    print(f"Rows: {len(out):,}  Videos: {out['Video'].nunique()}  Switches: {out['Switch'].sum()}")

if __name__ == "__main__":
    main()
