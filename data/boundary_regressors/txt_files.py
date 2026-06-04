import pandas as pd
import os

# ------------------
# CONFIG
# ------------------
INPUT_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\all_videos_kde_timeseries.csv"  # path to your file
OUTPUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\boundary_regressors"   # folder for txt files

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------
# LOAD DATA
# ------------------
df = pd.read_csv(INPUT_CSV)

# ------------------
# SPLIT AND SAVE
# ------------------
for video_name, subdf in df.groupby("VideoName"):
    out_name = os.path.splitext(video_name)[0] + "_boundary_density.txt"
    out_path = os.path.join(OUTPUT_DIR, out_name)

    subdf["BoundaryDensity"].to_csv(
        out_path,
        index=False,
        header=False
    )

    print(f"Saved: {out_path}")
