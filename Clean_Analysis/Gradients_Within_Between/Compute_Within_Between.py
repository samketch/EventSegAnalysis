# ====================================================================
# Gradient within vs between analysis for each gradient separately
# One CSV per gradient
# ====================================================================

import os
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

GRADIENT_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords.csv"
BOUNDARY_FILE = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\all_videos_consensus_boundaries.csv"

OUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\Gradients_Within_Between\Results"
os.makedirs(OUT_DIR, exist_ok=True)

gradient_cols = ["gradient_1", "gradient_2", "gradient_3", "gradient_4", "gradient_5"]

# -------------------------------------------------------------------
# Safe correlation that never errors
# -------------------------------------------------------------------
def window_corr(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    L = min(len(a), len(b))
    if L < 2:
        return np.nan
    a = a[:L]
    b = b[:L]
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return pearsonr(a, b)[0]

# -------------------------------------------------------------------
# Load input data
# -------------------------------------------------------------------
df = pd.read_csv(GRADIENT_CSV)
df = df.dropna(subset=["Run_time"])
df_bound = pd.read_csv(BOUNDARY_FILE)

videos = df["VideoName"].unique()
print("Found videos:", videos)

W = 5  # window size in seconds

# ===================================================================
# Main loop per gradient
# ===================================================================
for g in gradient_cols:

    print(f"\n============================")
    print(f"Processing gradient: {g}")
    print("============================")

    gradient_results = []

    # ===============================================================
    # Loop through videos for this gradient only
    # ===============================================================
    for vid in videos:

        print(f"\n  Video: {vid}")

        df_vid = df[df["VideoName"] == vid].sort_values("Run_time").copy()
        times = df_vid["Run_time"].to_numpy()
        gvals = df_vid[g].to_numpy()
        n = len(times)

        # Get boundaries for this video
        b = df_bound[df_bound["VideoName"] == vid]["Run_time"].dropna().to_numpy()
        if b.size == 0:
            print("    No boundaries, skipping")
            continue

        # Map boundaries to indices
        bound_idx = []
        for t in b:
            idx = int(np.argmin(np.abs(times - t)))
            bound_idx.append(idx)
        bound_idx = np.unique(bound_idx)
        bound_idx = bound_idx[bound_idx < n]

        # Ensure final index is included
        if bound_idx[-1] != n - 1:
            bound_idx = np.append(bound_idx, n - 1)

        # Define event starts and ends
        event_starts = np.concatenate(([0], bound_idx[:-1] + 1))
        event_ends = bound_idx + 1

        print(f"    Number of events: {len(event_starts)}")

        # ---------------------------------------------------------------
        # Loop through events
        # ---------------------------------------------------------------
        for e_idx, (s, e) in enumerate(zip(event_starts, event_ends), start=1):

            length = e - s
            if length < 4:
                continue

            # Within event
            mid = s + length // 2

            left_within = gvals[s:s + W]
            right_within = gvals[mid:mid + W]
            within_corr = window_corr(left_within, right_within)

            # Fake boundary across event (middle of second half)
            if e_idx < len(event_starts):
                fake = s + int(length / 2)

                left_fake = gvals[fake - W:fake]
                right_fake = gvals[fake:fake + W]
                fake_across = window_corr(left_fake, right_fake)
            else:
                fake_across = np.nan

            diff = np.nan
            if not np.isnan(within_corr) and not np.isnan(fake_across):
                diff = within_corr - fake_across

            gradient_results.append({
                "video": vid,
                "gradient": g,
                "event_index": e_idx,
                "start_idx": int(s),
                "end_idx": int(e),
                "start_time": float(times[s]),
                "end_time": float(times[e - 1]),
                "within_corr": within_corr,
                "fake_across_corr": fake_across,
                "difference": diff
            })

    # ---------------------------------------------------------------
    # Save results for this gradient only
    # ---------------------------------------------------------------

    df_g = pd.DataFrame(gradient_results)
    out_path = os.path.join(OUT_DIR, f"{g}_within_between.csv")
    df_g.to_csv(out_path, index=False)

    print(f"Saved: {out_path}")

print("\nDone. One CSV created per gradient.")

import pandas as pd
from scipy.stats import ttest_rel

for g in range(1, 6):
    df = pd.read_csv(f"C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\Clean_Analysis\\Gradients_Within_Between\\Results\\gradient_{g}_within_between.csv")

    df = df.dropna(subset=["within_corr", "fake_across_corr"])

    t, p = ttest_rel(df["within_corr"], df["fake_across_corr"], alternative="greater")

    print(f"Gradient {g}: t={t:.3f}, p={p:.6f}, mean diff={df['difference'].mean():.4f}")

