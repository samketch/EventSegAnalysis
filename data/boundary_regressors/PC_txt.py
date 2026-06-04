


import pandas as pd
import os

# ------------------
# CONFIG
# ------------------
INPUT_CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\boundary_regressors\c4_interpolated_pcas.xlsx"  # path to your file
OUTPUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\PC_regressors\PC1"   # folder for txt files



os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------
# LOAD DATA
# ------------------
df = pd.read_excel(INPUT_CSV)

# ------------------
# SPLIT AND SAVE
# ------------------
for pc in df.columns:
    out_name = os.path.splitext("PC1.txt")
    out_path = os.path.join(OUTPUT_DIR, out_name)

    pc["pc1"].to_csv(
        out_path,
        index=False,
        header=False
    )

    print(f"Saved: {out_path}")
