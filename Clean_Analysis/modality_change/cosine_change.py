import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ======================================================
# Paths (UNCHANGED)
# ======================================================
BASE_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings"
VISUAL_DIR = os.path.join(BASE_DIR, r"Visual_Embeddings\Frame_Embeddings\3d_model\outputs")
SEMANTIC_DIR = os.path.join(BASE_DIR, r"Semantic_Embeddings")
AUDIO_DIR = os.path.join(BASE_DIR, r"Audio_Embeddings\outputs")

OUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\modality_change\outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# ======================================================
# Helper functions
# ======================================================
def cosine_change(embeddings):
    diffs = []
    for i in range(len(embeddings) - 1):
        sim = cosine_similarity(
            embeddings[i].reshape(1, -1),
            embeddings[i + 1].reshape(1, -1),
        )[0, 0]
        diffs.append(1 - sim)
    diffs.append(np.nan)
    return np.array(diffs)


def zscore_within_video(x):
    mu = np.nanmean(x)
    sd = np.nanstd(x)
    if sd == 0 or np.isnan(sd):
        return np.full_like(x, np.nan)
    return (x - mu) / sd


def load_visual_embeddings(path):
    df = pd.read_csv(path)
    times = df["Time(s)"].values
    emb = df.drop(columns=["Time(s)"]).values
    return times, emb


def load_semantic_embeddings(path):
    df = pd.read_csv(path)
    times = df["time"].values

    def parse_embedding(s):
        s = s.strip().lstrip("[").rstrip("]")
        return np.fromstring(s, sep=" ")

    emb = np.vstack(df["embedding"].apply(parse_embedding).values)
    return times, emb


def load_audio_embeddings(path):
    emb = np.load(path)
    times = np.arange(len(emb)) * 1.0
    return times, emb


def resample_to_1hz(t_src, change_src, t_target):
    out = np.full(len(t_target), np.nan)
    j = 0

    for i, t in enumerate(t_target):
        while j + 1 < len(t_src) and t_src[j + 1] <= t:
            j += 1
        if j < len(change_src):
            out[i] = change_src[j]

    return out


# ======================================================
# Infer video list from visual embeddings
# ======================================================
videos = sorted([
    f.replace("_embeddings.csv", "")
    for f in os.listdir(VISUAL_DIR)
    if f.endswith("_embeddings.csv")
])

# ======================================================
# Main loop
# ======================================================
for vid in videos:
    print(f"Processing: {vid}")

    # ---------------- Visual (native 1 Hz) ----------------
    vis_path = os.path.join(VISUAL_DIR, f"{vid}_embeddings.csv")
    t_vis, vis_emb = load_visual_embeddings(vis_path)
    vis_change = cosine_change(vis_emb)
    vis_z = zscore_within_video(vis_change)

    # ---------------- Semantic (coarse) ----------------
    sem_path = os.path.join(SEMANTIC_DIR, f"{vid}_aligned_semantic.csv")
    t_sem, sem_emb = load_semantic_embeddings(sem_path)
    sem_change = cosine_change(sem_emb)
    sem_change_1hz = resample_to_1hz(t_sem, sem_change, t_vis)
    sem_z = zscore_within_video(sem_change_1hz)

    # ---------------- Audio (sub second) ----------------
    aud_path = os.path.join(AUDIO_DIR, f"{vid}_wav2vec2.npy")
    t_aud, aud_emb = load_audio_embeddings(aud_path)
    aud_change = cosine_change(aud_emb)
    aud_change_1hz = resample_to_1hz(t_aud, aud_change, t_vis)
    aud_z = zscore_within_video(aud_change_1hz)

    # ---------------- Save output ----------------
    df_out = pd.DataFrame({
        "Time(s)": t_vis,
        "VisualChange": vis_change,
        "SemanticChange": sem_change_1hz,
        "AudioChange": aud_change_1hz,
        "VisualChange_z": vis_z,
        "SemanticChange_z": sem_z,
        "AudioChange_z": aud_z,
    })

    out_csv = os.path.join(OUT_DIR, f"{vid}_cosine_change.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"Saved: {out_csv}")

print("\nAll videos processed.")
