import os
import numpy as np
import pandas as pd

# Input and output folders
in_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Audio_Embeddings\outputs"
out_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Audio_Embeddings\seconds_csv"
os.makedirs(out_dir, exist_ok=True)

# Wav2Vec2 frame characteristics
# Base model at 16 kHz produces about 50 frames per second
FRAME_HZ = 50.0
FRAME_DT = 1.0 / FRAME_HZ

# Loop through all embedding files
for fname in os.listdir(in_dir):
    if not fname.endswith(".npy"):
        continue

    print("Processing:", fname)

    # Load frame embeddings
    path = os.path.join(in_dir, fname)
    emb = np.load(path)     # shape [num_frames, 768]
    num_frames = emb.shape[0]

    # Compute timestamps for each frame
    frame_times = np.arange(num_frames) * FRAME_DT

    # Determine number of integer seconds
    max_sec = int(frame_times[-1])

    # Storage for second by second embeddings
    per_sec_rows = []

    for sec in range(max_sec + 1):
        mask = (frame_times >= sec) & (frame_times < sec + 1)

        if mask.sum() == 0:
            # pad with zeros if no frames in this second
            avg_vec = np.zeros((768,))
        else:
            avg_vec = emb[mask].mean(axis=0)

        per_sec_rows.append(avg_vec)

    # Build dataframe
    df = pd.DataFrame(per_sec_rows)
    df.insert(0, "second", np.arange(len(per_sec_rows)))

    # Name output
    out_name = fname.replace(".npy", "_1Hz.csv")
    out_path = os.path.join(out_dir, out_name)

    df.to_csv(out_path, index=False)
    print("Saved:", out_path, "shape:", df.shape)
