import os
import pandas as pd
import numpy as np

# ============================================================
# Paths
# ============================================================

SEM_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Semantics\Semantics_PerSecond"
MASTER_PATH = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords_with_KDE_PCA.csv"

OUT_PATH = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_with_KDE_PCA_Semantics.csv"

# Mapping from semantic file names to VideoName labels in the master dataset
VIDEO_MAP = {
    "12_years_aligned_semantic_persec.csv": "12 years_6m.mp4",
    "500Days_aligned_semantic_persec.csv": "Movie Task-summer",
    "shawshank_aligned_semantic_persec.csv": "shawshank clip_6m.mp4",
    "prestige_aligned_semantic_persec.csv": "the_prestige_6m.mp4",
    "backToFuture_aligned_semantic_persec.csv": "back to the future_6m.mp4",
    "c4_aligned_semantic_persec.csv": "Movie Task-c4",
    "lms_aligned_semantic_persec.csv": "Movie Task-lms",
    "pulpFiction_aligned_semantic_persec.csv": "pulp_fiction_6m.mp4"
}
import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# Load master dataset
# ============================================================

df_master = pd.read_csv(MASTER_PATH)

# ============================================================
# Load and prepare semantic embedding files
# ============================================================

semantic_frames = []

for file in os.listdir(SEM_DIR):
    if not file.endswith("_semantic_persec.csv"):
        continue
    
    if file not in VIDEO_MAP:
        print("Skipping unrecognized file:", file)
        continue

    print("Loading:", file)
    video = VIDEO_MAP[file]
    path = os.path.join(SEM_DIR, file)

    df_sem = pd.read_csv(path)

    # Identify embedding columns
    embed_cols = [c for c in df_sem.columns if c != "Run_time"]

    # Rename embed columns to embed_0, embed_1, ...
    new_names = {c: f"embed_{i}" for i, c in enumerate(embed_cols)}
    df_sem = df_sem.rename(columns=new_names)

    embed_cols = [c for c in df_sem.columns if c.startswith("embed_")]

    # Compute cosine distance from previous second
    distances = [np.nan]  # first second has no previous

    for i in range(1, len(df_sem)):
        v1 = df_sem.loc[i, embed_cols].values.reshape(1, -1)
        v0 = df_sem.loc[i - 1, embed_cols].values.reshape(1, -1)

        sim = cosine_similarity(v1, v0)[0, 0]
        dist = 1 - sim
        distances.append(dist)

    df_sem["SemanticDistPrev"] = distances

    # Add metadata
    df_sem["VideoName"] = video
    df_sem["Run_time"] = df_sem["Run_time"].astype(int)

    semantic_frames.append(df_sem)

df_sem_all = pd.concat(semantic_frames, ignore_index=True)

# ============================================================
# Merge with master dataset
# ============================================================

df_merged = df_master.merge(
    df_sem_all,
    on=["VideoName", "Run_time"],
    how="left"
)

df_merged.to_csv(OUT_PATH, index=False)

print("Saved merged dataset with semantics and distances:", OUT_PATH)
print("Shape:", df_merged.shape)
missing = df_merged.filter(like="embed_").isna().sum().sum()
print("Missing embedding values:", missing)
