import os
import numpy as np
import pandas as pd

# ==========================================================
# CONFIG — uses precomputed consensus boundaries
# ==========================================================
BOUNDARY_FILE = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\EventSeg\KDE\KDE_Results\all_videos_consensus_boundaries.csv"
OUTPUT_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\EventSeg\KDE\Event_Lengths"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SPECIAL_11MIN = ["Movie Task-summer", "Movie Task-lms", "Movie Task-c4"]

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_csv(BOUNDARY_FILE)
df = df.rename(columns=lambda c: c.strip())  # trim whitespace

# Expect columns: VideoName, ConsensusTime(s)
if "VideoName" not in df.columns or not any("Time" in c for c in df.columns):
    raise ValueError("Expected columns 'VideoName' and 'ConsensusTime(s)' in consensus_boundaries.csv")

time_col = [c for c in df.columns if "Time" in c][0]
df = df.rename(columns={time_col: "ConsensusTime(s)"})

results = []

# ==========================================================
# MAIN LOOP
# ==========================================================
for vid, g in df.groupby("VideoName"):
    g = g.sort_values("ConsensusTime(s)")
    peak_times = g["ConsensusTime(s)"].values

    # Duration logic (not strictly needed, but preserved for consistency)
    if any(x in vid for x in SPECIAL_11MIN):
        dur = 11 * 60
    else:
        dur = 6 * 60

    # --- Compute event lengths
    if len(peak_times) > 0:
        diffs = np.diff(peak_times)
        mean_len = np.mean(diffs) if len(diffs) > 0 else np.nan
        median_len = np.median(diffs) if len(diffs) > 0 else np.nan
        std_len = np.std(diffs) if len(diffs) > 0 else np.nan
        n_events = len(peak_times) + 1  # always one more event than boundaries
    else:
        diffs = []
        mean_len = median_len = std_len = np.nan
        n_events = 1  # the entire movie = one event if no boundaries


    results.append({
        "Video": vid,
        "Num_ConsensusBoundaries": len(peak_times),
        "Num_Events": n_events,
        "Mean_EventLength_s": mean_len,
        "Median_EventLength_s": median_len,
        "SD_EventLength_s": std_len
    })

    # --- Save per-video file
    per_video_csv = os.path.join(OUTPUT_DIR, f"{vid.replace(' ', '_')}_event_lengths.csv")
    pd.DataFrame({
        "BoundaryIndex": np.arange(1, len(peak_times) + 1),
        "ConsensusTime(s)": peak_times,
        "IntervalToNext_s": np.append(np.diff(peak_times), np.nan)
    }).to_csv(per_video_csv, index=False)

    print(f"✅ {vid}: {len(peak_times)} boundaries, mean event = {mean_len:.1f}s")

# ==========================================================
# SAVE SUMMARY
# ==========================================================
summary = pd.DataFrame(results)
summary_path = os.path.join(OUTPUT_DIR, "event_length_summary.csv")
summary.to_csv(summary_path, index=False)

print("\n🎬 Done! Summary saved to:")
print(summary_path)
