# ====================================================================
# Gradient RSA using time-lag correlations
# One RSA per gradient per video with no windowing
# RSA[i, j] = correlation at lag (j - i)
# ====================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

GRADIENT_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords.csv"
RSA_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\Gradient_RSA\RSA_Matrices"

os.makedirs(RSA_DIR, exist_ok=True)

gradient_cols = ["gradient_1", "gradient_2", "gradient_3", "gradient_4", "gradient_5"]

df = pd.read_csv(GRADIENT_CSV)
df = df.dropna(subset=["Run_time"])

videos = df["VideoName"].unique()

for vid in videos:
    print(f"\nProcessing video: {vid}")

    sub = df[df["VideoName"] == vid].sort_values("Run_time")

    # Extract gradients
    data = sub[gradient_cols].to_numpy()

    # Z score each gradient dimension within this video
    mean_vals = data.mean(axis=0)
    std_vals = data.std(axis=0)
    std_vals[std_vals == 0] = 1
    data_z = (data - mean_vals) / std_vals

    # RSA using cosine similarity on 5D vectors
    rsa = cosine_similarity(data_z)

    # Save matrix
    np.save(os.path.join(RSA_DIR, f"{vid}_Gradient5D_RSA.npy"), rsa)

    # Plot
    plt.figure(figsize=(6, 5))
    plt.imshow(rsa, cmap="viridis", vmin=-1, vmax=1, origin="lower")
    plt.colorbar(label="Cosine similarity")
    plt.title(f"Gradient RSA (5D) for {vid}")
    plt.xlabel("Time index")
    plt.ylabel("Time index")
    plt.tight_layout()
    plt.savefig(os.path.join(RSA_DIR, f"{vid}_Gradient5D_RSA.png"))
    plt.close()

print("\nAll 5D gradient RSA matrices created.")
