import pandas as pd
import numpy as np
import os
import glob

# -------------------------------
# Directories
# -------------------------------

COORDS_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Individual_Vids"
OUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset"

if not os.path.exists(OUT_DIR):
    os.makedirs(OUT_DIR)

# -------------------------------
# 1. Load and combine gradient TR coordinate files
# -------------------------------

coord_files = glob.glob(os.path.join(COORDS_DIR, "*_coords_clip.csv"))
df_list = []

mapping = {
    "500daysofsummer": "Movie Task-summer",
    "twelveyearsaslave": "12 years_6m.mp4",
    "theshawshankredemption": "shawshank clip_6m.mp4",
    "theprestige": "the_prestige_6m.mp4",
    "citizenfour": "Movie Task-c4",
    "littlemisssunshine": "Movie Task-lms",
    "backtothefuture": "back to the future_6m.mp4",
    "pulpfiction": "pulp_fiction_6m.mp4"
}

for file in coord_files:
    print(f"Processing file: {file}")
    df = pd.read_csv(file)

    # Map video names
    VideoName = os.path.basename(file).replace("_coords_clip.csv", "")
    if VideoName in mapping:
        VideoName = mapping[VideoName]

    df["VideoName"] = VideoName
    df_list.append(df)

df_coords = pd.concat(df_list, ignore_index=True)
print(df_coords.head())

coords_out = os.path.join(OUT_DIR, "Full_Dataset_coords.csv")
df_coords.to_csv(coords_out, index=False)
print("Saved full dataset coordinates to:", coords_out)


# -------------------------------
# 2. Load KDE time series
# -------------------------------

kde_file = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\all_videos_kde_timeseries.csv"
df_kde = pd.read_csv(kde_file)

# Keep gradient Run_time unchanged (starts at 1)
df_coords["Run_time"] = df_coords["Run_time"].round().astype(int)

# Drop KDE row at time zero
df_kde = df_kde[df_kde["Run_time"] != 0]

# Ensure KDE Run_time is integer
df_kde["Run_time"] = df_kde["Run_time"].round().astype(int)


# Merge KDE into gradient coordinates
df_merged = pd.merge(
    df_coords,
    df_kde,
    on=["VideoName", "Run_time"],
    how="left"
)

# Fill missing density at end of movies with zero
df_merged["BoundaryDensity"] = df_merged["BoundaryDensity"].fillna(0)

merged_out = os.path.join(OUT_DIR, "Full_Dataset_coords_with_KDE.csv")
df_merged.to_csv(merged_out, index=False)
print("Saved full dataset coordinates with KDE to:", merged_out)

print("Missing values after merge:")
print(df_merged.isna().sum())


# -------------------------------
# 3. Load PCA master file
# -------------------------------

pca_file = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\merged_output.csv"
df_pca = pd.read_csv(pca_file)
df_grad = pd.read_csv(merged_out)  # Reload with KDE included


# Fix PCA video names to match gradient names
name_map = {
    "pulp_fiction_6m.mp4": "pulp_fiction_6m.mp4",
    "12 years_6m.mp4": "12 years_6m.mp4",
    "shawshank clip_6m.mp4": "shawshank clip_6m.mp4",
    "the_prestige_6m.mp4": "the_prestige_6m.mp4",
    "back to the future_6m.mp4": "back to the future_6m.mp4",
    "Movie Task-lms": "Movie Task-lms",
    "Movie Task-c4": "Movie Task-c4",
    "Movie Task-summer": "Movie Task-summer"
}

df_pca["VideoName"] = df_pca["VideoName"].str.strip()
df_pca["VideoName"] = df_pca["VideoName"].map(name_map)
df_pca = df_pca.dropna(subset=["VideoName"])


# -------------------------------
# 4. Interpolate PCA to TR level for each video using np.interp
#    and skip the first 60 or 75 seconds depending on video
# -------------------------------

pca_cols = ["PCA_1", "PCA_2", "PCA_3", "PCA_4", "PCA_5"]
pca_interp_list = []

long_videos = ["Movie Task-lms", "Movie Task-summer", "Movie Task-c4"]

for vid in df_grad["VideoName"].unique():

    # Gradient time grid for this video
    vid_grad = df_grad[df_grad["VideoName"] == vid]
    seconds = sorted(vid_grad["Run_time"].unique())
    sec_min, sec_max = min(seconds), max(seconds)

    # Determine warmup window
    if vid in long_videos:
        warmup = 75
    else:
        warmup = 60

    # Skip warmup period for PCA interpolation
    target_seconds = np.arange(sec_min, sec_max + 1)
    target_seconds = target_seconds[target_seconds >= warmup]

    # PCA rows
    vid_pca = df_pca[df_pca["VideoName"] == vid]
    if len(vid_pca) == 0:
        continue

    # Time column name
    time_col = "Run_time" if "Run_time" in vid_pca.columns else "runTime"

    # Remove PCA samples that fall before warmup period
    vid_pca = vid_pca[vid_pca[time_col] >= warmup]
    if len(vid_pca) == 0:
        continue

    # Observed PCA timepoints
    probe_times = vid_pca[time_col].values.astype(float)

    # Interpolate PCA columns
    interp_dict = {}
    for col in pca_cols:
        interp_dict[col] = np.interp(target_seconds, probe_times, vid_pca[col].values)

    # Build output for this video
    out = pd.DataFrame({
        "VideoName": vid,
        "Run_time": target_seconds
    })

    for col in pca_cols:
        out[col] = interp_dict[col]

    pca_interp_list.append(out)

df_pca_interp = pd.concat(pca_interp_list, ignore_index=True)




# -------------------------------
# 5. Merge interpolated PCA into final dataset
# -------------------------------

df_final = pd.merge(
    df_grad,
    df_pca_interp,
    on=["VideoName", "Run_time"],
    how="left"
)

out_file = os.path.join(OUT_DIR, "Full_Dataset_coords_with_KDE_PCA.csv")
df_final.to_csv(out_file, index=False)
print("Saved interpolated PCA merged dataset to:", out_file)

print(df_final.head())
print(df_final.isna().sum())
