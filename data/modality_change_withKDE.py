import os
import pandas as pd

# ======================================================
# Paths
# ======================================================
MASTER_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Interpolated_Gradient_PCA_KDE_timecourse.csv"
CHANGE_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\modality_change\outputs"
OUT_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\master_with_modality_change.csv"

# ======================================================
# Video name mapping
# ======================================================
mapping = {
    "500Days": "Movie Task-summer",
    "12_years": "12 years_6m.mp4",
    "shawshank": "shawshank clip_6m.mp4",
    "prestige": "the_prestige_6m.mp4",
    "c4": "Movie Task-c4",
    "lms": "Movie Task-lms",
    "backToFuture": "back to the future_6m.mp4",
    "pulpFiction": "pulp_fiction_6m.mp4",
}

# ======================================================
# Load master dataframe
# ======================================================
df_master = pd.read_csv(MASTER_CSV)

df_master["VideoName"] = df_master["VideoName"].astype(str)
df_master["Time"] = df_master["Time"].astype(int)

# ======================================================
# Load and concatenate modality change files
# ======================================================
change_dfs = []

for fname in os.listdir(CHANGE_DIR):
    if not fname.endswith("_cosine_change.csv"):
        continue

    short_name = fname.replace("_cosine_change.csv", "")

    if short_name not in mapping:
        raise ValueError(f"Unmapped video name: {short_name}")

    video_name = mapping[short_name]
    path = os.path.join(CHANGE_DIR, fname)

    df = pd.read_csv(path)

    # Rename and align
    df = df.rename(columns={"Time(s)": "Time"})
    df["VideoName"] = video_name
    df["Time"] = df["Time"].astype(int)

    change_dfs.append(df)

df_change_all = pd.concat(change_dfs, ignore_index=True)

# ======================================================
# Merge onto master
# ======================================================
df_merged = pd.merge(
    df_master,
    df_change_all,
    on=["VideoName", "Time"],
    how="left",
)

# ======================================================
# Sanity check
# ======================================================
modality_cols = ["VisualChange_z", "SemanticChange_z", "AudioChange_z"]
print("NA counts after merge:")
print(df_merged[modality_cols].isna().sum())

# ======================================================
# Save
# ======================================================
df_merged.to_csv(OUT_CSV, index=False)
print(f"Saved merged file to:\n{OUT_CSV}")
