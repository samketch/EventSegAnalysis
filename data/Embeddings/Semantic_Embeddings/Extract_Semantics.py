import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import os

# ============================================================
# CONFIG
# ============================================================

TRANSCRIPT_DIR = os.path.join(os.getcwd(), "data", "Semantics", "Transcripts")
OUTPUT_DIR = os.path.join(os.getcwd(), "data", "Semantics", "Semantics_PerSecond")

MODEL_NAME = "all-MiniLM-L6-v2"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Loading embedding model {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)


# ============================================================
# FUNCTION: Build per second semantic embedding timecourse
# ============================================================

def create_per_second_embeddings(df):
    """
    df must have: start (float seconds), text (string)
    Output: per second semantic embedding matrix
    """

    # Embed each transcript line
    embeddings = model.encode(df["text"].tolist(), show_progress_bar=False)
    df["embedding"] = list(embeddings)

    # Determine max timestamp
    max_time = int(df["start"].max()) + 2

    # Initialize per second array
    per_second_embeddings = np.zeros((max_time, embeddings.shape[1]))

    # Assign embedding from each subtitle line to all seconds until next line
    for i in range(len(df)):
        start = int(df.loc[i, "start"])
        emb = df.loc[i, "embedding"]

        if i < len(df) - 1:
            end = int(df.loc[i + 1, "start"])
        else:
            end = max_time

        per_second_embeddings[start:end] = emb

    # Forward fill initial zeros if first subtitle begins after second 0
    if df.loc[0, "start"] > 0:
        first_emb = df.loc[0, "embedding"]
        per_second_embeddings[: int(df.loc[0, "start"])] = first_emb

    return per_second_embeddings


# ============================================================
# PROCESS TRANSCRIPTS
# ============================================================

for file in os.listdir(TRANSCRIPT_DIR):
    if not file.endswith(".csv"):
        continue
    if file == "practice_clip_aligned.csv":
        continue

    print(f"\nProcessing {file}...")

    df = pd.read_csv(os.path.join(TRANSCRIPT_DIR, file))

    if not {"start", "text"}.issubset(df.columns):
        print(f"Skipping {file}, missing required columns")
        continue

    # Make per second embedding matrix
    emb_matrix = create_per_second_embeddings(df)

    # Create dataframe
    sem_df = pd.DataFrame(emb_matrix)
    sem_df.insert(0, "Run_time", np.arange(len(sem_df)))

    # Save raw embeddings
    out_csv = os.path.join(OUTPUT_DIR, file.replace(".csv", "_semantic_persec.csv"))
    sem_df.to_csv(out_csv, index=False)
    print(f"Saved per second embeddings: {out_csv}")

print("\nFinished per second semantic extraction.")
