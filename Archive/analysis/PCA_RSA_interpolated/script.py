# =====================================================================
# PCA_RSA_fromInterpolatedTimecourse_fixed.py
# =====================================================================
# For each video and each PCA component:
#   1) Load interpolated PCA values (1 Hz)
#   2) Skip the first interval after the first probe:
#        10 s for regular videos
#        15 s for long videos (lms, c4, summer)
#   3) Average PCA across participants per video per second
#   4) Compute RSA on the remaining PCA values
#   5) Save RSA as CSV and optional plots
# =====================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------- CONFIG --------------------
INPUT_FILE = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Interpolated_PCA_KDE_timecourse.csv"
OUTPUT_ROOT = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\analysis\PCA_RSA_interpolated"
os.makedirs(OUTPUT_ROOT, exist_ok=True)

SAVE_PLOTS = True
LONG_VIDEOS = ["lms", "c4", "summer"]

# -------------------- HELPERS --------------------
def is_long_video(name: str) -> bool:
    """Return True if video name contains string tags in LONG_VIDEOS."""
    name = name.lower()
    return any(tag in name for tag in LONG_VIDEOS)

def compute_rsa(values: np.ndarray) -> np.ndarray:
    """
    Compute RSA as normalized pairwise similarity between PCA values.
    values: 1D array of PCA values at consecutive seconds.
    """
    vals = np.asarray(values, dtype=float)

    if vals.size == 0:
        return np.empty((0, 0))
    if np.all(np.isnan(vals)) or np.nanstd(vals) == 0:
        return np.full((len(vals), len(vals)), np.nan)

    z = (vals - np.nanmean(vals)) / np.nanstd(vals)
    sim = np.outer(z, z)
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim

# -------------------- MAIN --------------------
def main():
    df = pd.read_csv(INPUT_FILE)

    df["VideoName"] = df["VideoName"].astype(str).str.strip()
    df["idno"] = df["idno"].astype(str).str.strip()
    df["Time"] = pd.to_numeric(df["Time"], errors="coerce")



    pca_cols = [c for c in df.columns if c.startswith("PCA_")]
    if len(pca_cols) == 0:
        print("No PCA_ columns found.")
        return
    
    # Clean numeric PCA columns and enforce integer time indexing
    df["Time"] = pd.to_numeric(df["Time"], errors="coerce").round().astype(int)

    for c in pca_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Ensure no accidental duplicate rows
    df = df.drop_duplicates(subset=["VideoName", "idno", "Time"])

    # Sort to enforce consistent row order
    df = df.sort_values(["VideoName", "idno", "Time"])

    videos = sorted(df["VideoName"].unique())
    print(f"Found {len(videos)} videos.")

    for vid in videos:
        vid_df = df[df["VideoName"] == vid].copy()
        vid_df = vid_df.sort_values(["idno", "Time"])

        long_flag = is_long_video(vid)
        skip_seconds = 15.0 if long_flag else 10.0

        first_t = vid_df["Time"].min()
        rsa_start = first_t + skip_seconds

        trimmed = vid_df[vid_df["Time"] >= rsa_start]

        if trimmed.empty:
            print(f"Warning: {vid} has no data after trimming.")
            continue

        # Now average across participants AFTER trimming
        avg_df = (
            trimmed.groupby(["VideoName", "Time"], as_index=False)[pca_cols]
            .mean()
            .sort_values("Time")
        )

        times_used = avg_df["Time"].values
        print(f"{vid}: using {len(times_used)} seconds for RSA starting at t = {rsa_start}")

        # Output by PCA
        for pca in pca_cols:
            out_dir = os.path.join(OUTPUT_ROOT, pca)
            os.makedirs(out_dir, exist_ok=True)

            values = pd.to_numeric(avg_df[pca], errors="coerce").values

            # RSA
            rsa_mat = compute_rsa(values)

            out_csv = os.path.join(out_dir, f"{vid}_RSA.csv")
            pd.DataFrame(rsa_mat).to_csv(out_csv, index=False)

            print(f"Saved RSA for {vid}, {pca}: shape {rsa_mat.shape}")

            if SAVE_PLOTS:
                plt.figure(figsize=(6, 5))
                plt.imshow(rsa_mat, cmap="coolwarm", origin="lower", vmin=-1, vmax=1, aspect="auto")
                plt.title(f"{pca} RSA for {vid}")
                plt.xlabel("Time index")
                plt.ylabel("Time index")
                plt.colorbar(label="similarity (z product)")
                plt.tight_layout()
                out_png = os.path.join(out_dir, f"{vid}_RSA_1s.png")
                plt.savefig(out_png, dpi=150)
                plt.close()

if __name__ == "__main__":
    main()
