# =====================================================================
# Does dominant PCA change at event boundaries? (LMM version)
# =====================================================================

import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# ---------------- CONFIG ----------------
THOUGHT_FILE = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA\Thought_Boundaries\ThoughtBoundaries_DominantPCA.csv"
EVENT_FILE   = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\EventSeg\KDE\KDE_Results\all_videos_consensus_boundaries.csv"
OUTPUT_CSV   = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\PCA\Thought_Boundaries\EventBounds_ThougtBounds\DominantPCA_BoundaryAssociation_LMM.csv"

WINDOW = 5.0  # seconds around event boundary

# ---------------- Load data ----------------
thought = pd.read_csv(THOUGHT_FILE)
event = pd.read_csv(EVENT_FILE)

# detect relevant columns
video_col = [c for c in event.columns if any(k in c.lower() for k in ["video", "task", "movie", "file"])][0]
time_col = [c for c in event.columns if any(k in c.lower() for k in ["time", "sec", "boundary"])][0]

event["Video_clean"] = event[video_col].astype(str).str.lower().str.strip()
event["boundary_sec"] = pd.to_numeric(event[time_col], errors="coerce")
event = event.dropna(subset=["boundary_sec"])

thought["Video_clean"] = thought["Video"].astype(str).str.lower().str.strip()
thought["Run_time"] = pd.to_numeric(thought["Run_time"], errors="coerce")

# ---------------- Create boundary flag per timepoint ----------------
merged_list = []
for vid, sub in thought.groupby("Video_clean"):
    e_sub = event[event["Video_clean"] == vid]
    if e_sub.empty:
        continue

    e_times = e_sub["boundary_sec"].values
    sub = sub.copy()
    sub["IsBoundary"] = [np.any(np.abs(e_times - t) <= WINDOW) for t in sub["Run_time"]]
    merged_list.append(sub)

df = pd.concat(merged_list, ignore_index=True)
df = df.dropna(subset=["Switch", "IsBoundary"])

# ensure numeric and categorical consistency
df["Switch"] = df["Switch"].astype(int)
df["IsBoundary"] = df["IsBoundary"].astype(int)
df["Video_clean"] = df["Video_clean"].astype("category")

# ---------------- Linear Mixed Model ----------------
# Model: Switch ~ IsBoundary + (1|Video)
# Tests if the likelihood of a PCA switch increases near event boundaries

print("Running LMM: Switch ~ IsBoundary + (1|Video_clean)...")

model = smf.mixedlm("Switch ~ IsBoundary", df, groups=df["Video_clean"])
fit = model.fit(reml=False)

# ---------------- Save and summarize ----------------
summary_text = fit.summary().as_text()
print(summary_text)

# Save output table
output_summary_path = OUTPUT_CSV.replace(".csv", "_summary.txt")
with open(output_summary_path, "w") as f:
    f.write(summary_text)

# Save per-video descriptive stats
video_summary = df.groupby("Video_clean").agg(
    n_timepoints=("Run_time", "count"),
    n_switches=("Switch", "sum"),
    n_boundaries=("IsBoundary", "sum"),
    mean_switch_rate=("Switch", "mean"),
    mean_boundary_rate=("IsBoundary", "mean")
).reset_index()
video_summary.to_csv(OUTPUT_CSV, index=False)

print(f"\n✅ LMM complete. Results saved to:\n{OUTPUT_CSV}\n{output_summary_path}")
