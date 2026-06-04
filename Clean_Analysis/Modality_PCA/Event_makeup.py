import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_distances
from sklearn.cluster import KMeans
import statsmodels.api as sm

# ================================================================
# Paths
# ================================================================

sem_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Semantics\Semantics_PerSecond"
vis_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Neural_model\Frame_Embeddings"
aud_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Audio_Embeddings\seconds_csv"

master_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\Modality_PCA\outputs\MASTER_AllModalities_PerSecond.csv"

out_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\Modality_Change"
os.makedirs(out_dir, exist_ok=True)

videos = [
    "12_years",
    "500Days",
    "lms",
    "pulpFiction",
    "shawshank",
    "backToFuture",
    "prestige",
    "c4",
]

# ================================================================
# Helper: give correct column names
# ================================================================

def load_and_fix_sem(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"Run_time": "second"})
    feature_cols = [c for c in df.columns if c != "second"]
    df = df[["second"] + feature_cols]
    df = df.rename(columns={c: f"sem_{c}" for c in feature_cols})
    return df

def load_and_fix_vis(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"Time(s)": "second"})
    feature_cols = [c for c in df.columns if c != "second"]
    df = df[["second"] + feature_cols]
    df = df.rename(columns={c: f"vis_{c}" for c in feature_cols})
    return df

def load_and_fix_aud(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"second": "second"})
    feature_cols = [c for c in df.columns if c != "second"]
    df = df[["second"] + feature_cols]
    df = df.rename(columns={c: f"aud_{c}" for c in feature_cols})
    return df

# ================================================================
# Helper: compute cosine change for a given prefix
# ================================================================

def compute_change(df, prefix):
    cols = [c for c in df.columns if c.startswith(prefix)]
    mat = df[cols].values
    d = np.zeros(len(df))
    for i in range(1, len(df)):
        d[i] = cosine_distances(mat[i:i+1], mat[i-1:i])[0, 0]
    return d

# ================================================================
# Step 1: Compute change per video
# ================================================================

all_change_rows = []

for vid in videos:
    print("\nProcessing video:", vid)

    sem_path = os.path.join(sem_dir, f"{vid}_aligned_semantic_persec.csv")
    vis_path = os.path.join(vis_dir, f"{vid}_embeddings.csv")
    aud_path = os.path.join(aud_dir, f"{vid}_wav2vec2_1Hz.csv")

    sem_df = load_and_fix_sem(sem_path)
    vis_df = load_and_fix_vis(vis_path)
    aud_df = load_and_fix_aud(aud_path)

    merged = sem_df.merge(vis_df, on="second").merge(aud_df, on="second")

    merged["semantic_change"] = compute_change(merged, "sem_")
    merged["visual_change"] = compute_change(merged, "vis_")
    merged["audio_change"] = compute_change(merged, "aud_")

    merged.insert(0, "VideoName", vid)

    out_path = os.path.join(out_dir, f"{vid}_modality_change.csv")
    merged.to_csv(out_path, index=False)
    print("Saved:", out_path)

    all_change_rows.append(merged)

# ================================================================
# Step 2: Combine and merge with master
# ================================================================

all_change_df = pd.concat(all_change_rows, ignore_index=True)
change_all_path = os.path.join(out_dir, "AllVideos_ModalityChange.csv")
all_change_df.to_csv(change_all_path, index=False)
print("\nSaved combined modality change file:", change_all_path)

master_df = pd.read_csv(master_path)

master_df["VideoName"] = master_df["VideoName"].str.replace(".mp4", "", regex=False)
master_df["VideoName"] = master_df["VideoName"].str.replace(" ", "_")

df = master_df.merge(
    all_change_df[["VideoName", "second", "semantic_change", "visual_change", "audio_change"]],
    on=["VideoName", "second"],
    how="left"
)

merged_path = os.path.join(out_dir, "MASTER_with_ModalityChange.csv")
df.to_csv(merged_path, index=False)
print("Saved master with modality change:", merged_path)

# ================================================================
# Step 3: Boundary vs non boundary stats
# ================================================================

kde_col = "KDE_density"
thresh = df[kde_col].quantile(0.90)
df["is_boundary"] = (df[kde_col] >= thresh).astype(int)

mods = ["semantic_change", "visual_change", "audio_change"]

summary_rows = []
for m in mods:
    b = df[df.is_boundary == 1][m].mean()
    nb = df[df.is_boundary == 0][m].mean()
    summary_rows.append({
        "modality": m,
        "mean_boundary": b,
        "mean_nonboundary": nb,
        "difference": b - nb
    })

summary_df = pd.DataFrame(summary_rows)
summary_out = os.path.join(out_dir, "Boundary_vs_NonBoundary_ModalityChange.csv")
summary_df.to_csv(summary_out, index=False)
print("\nSaved boundary summary:", summary_out)
print(summary_df)

# ================================================================
# Step 4: Regression
# ================================================================

X = df[mods]
X = sm.add_constant(X)
y = df[kde_col]

model = sm.OLS(y, X).fit()

reg_out = os.path.join(out_dir, "Regression_KDE_on_ModalityChange.txt")
with open(reg_out, "w") as f:
    f.write(model.summary().as_text())

print("\nSaved regression results:", reg_out)

# ================================================================
# Step 5: Boundary clustering
# ================================================================

boundary_df = df[df.is_boundary == 1].copy()

Xb = boundary_df[mods]
valid_mask = Xb.notna().all(axis=1)
Xb_valid = Xb[valid_mask]

k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
labels = kmeans.fit_predict(Xb_valid)

boundary_df["boundary_cluster"] = np.nan
boundary_df.loc[valid_mask, "boundary_cluster"] = labels

cluster_path = os.path.join(out_dir, "Boundary_Clusters.csv")
boundary_df.to_csv(cluster_path, index=False)
print("\nSaved boundary clusters:", cluster_path)

cluster_profiles = boundary_df.dropna(subset=["boundary_cluster"]).groupby("boundary_cluster")[mods].mean()
profiles_path = os.path.join(out_dir, "Boundary_Cluster_Profiles.csv")
cluster_profiles.to_csv(profiles_path)
print("Saved cluster profiles:", profiles_path)
