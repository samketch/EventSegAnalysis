from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np
import os

visual_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\3d_model\outputs"
semantic_dir = r"C:\Users\Sam\Documents\GitHub\Event-Segmentation-Battery\Analysis\event_seg analysis\Analyzed_Data\Semantics\1sec"
audio_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Audio_Embeddings\seconds_csv"

output_root = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\embedding_regressors\outputs"
os.makedirs(output_root, exist_ok=True)

vis_output = os.path.join(output_root, "visual_change")
sem_output = os.path.join(output_root, "semantic_change")
audio_output = os.path.join(output_root, "audio_change")
os.makedirs(vis_output, exist_ok=True)
os.makedirs(sem_output, exist_ok=True)
os.makedirs(audio_output, exist_ok=True)

vis_files = sorted([f for f in os.listdir(visual_dir) if f.endswith("_embeddings.csv")])
sem_files = sorted([f for f in os.listdir(semantic_dir) if f.endswith("_persec.csv")])
audio_files = sorted([f for f in os.listdir(audio_dir) if f.endswith("_1Hz.csv")])

def drop_time_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop a time/index column if present. Otherwise drop first column as fallback.
    """
    time_like = {"Time(s)", "Time", "time", "t", "sec", "seconds", "timestamp"}
    cols = list(df.columns)

    # If any known time-like column name is present, drop it
    for c in cols:
        if str(c).strip() in time_like:
            return df.drop(columns=[c])

    # Otherwise, if first column looks non-embedding (often time), drop it
    if len(cols) > 0:
        return df.iloc[:, 1:]
    return df

def compute_change(df: pd.DataFrame) -> list:
    """
    Compute 1 - cosine similarity between consecutive rows.
    Returns a list of length n_rows with a trailing NaN.
    """
    emb = drop_time_col(df).copy()
    emb = emb.apply(pd.to_numeric, errors="coerce")

    # If coercion created NaNs, drop those rows (prevents cosine_similarity errors)
    emb = emb.dropna(axis=0, how="any")

    diffs = []
    for i in range(len(emb) - 1):
        sim = cosine_similarity([emb.iloc[i].values], [emb.iloc[i + 1].values])[0, 0]
        diffs.append(1 - sim)
    diffs.append(np.nan)
    return diffs

# --------------------
# Visual
# --------------------
for vis_file in vis_files:
    df = pd.read_csv(os.path.join(visual_dir, vis_file))  # read header normally
    diffs = compute_change(df)

    out_change = os.path.join(vis_output, f"{os.path.splitext(vis_file)[0]}_visualchange.txt")
    pd.DataFrame({"VisualChange": diffs}).to_csv(out_change, index=False, header=False)
    print(f"Saved visual change: {out_change}")

# --------------------
# Semantic
# --------------------
for sem_file in sem_files:
    df = pd.read_csv(os.path.join(semantic_dir, sem_file))  # read header normally
    diffs = compute_change(df)

    out_change = os.path.join(sem_output, f"{os.path.splitext(sem_file)[0]}_semanticchange.txt")
    pd.DataFrame({"SemanticChange": diffs}).to_csv(out_change, index=False, header=False)
    print(f"Saved semantic change: {out_change}")

# --------------------
# Audio
# --------------------
for audio_file in audio_files:
    df = pd.read_csv(os.path.join(audio_dir, audio_file))  # read header normally
    diffs = compute_change(df)

    out_change = os.path.join(audio_output, f"{os.path.splitext(audio_file)[0]}_audiochange.txt")
    pd.DataFrame({"AudioChange": diffs}).to_csv(out_change, index=False, header=False)
    print(f"Saved audio change: {out_change}")

print("All done.")
