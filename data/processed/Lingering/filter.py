import os
import pandas as pd

# =====================================
# CONFIG
# =====================================
LINGER_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\raw\lingering_response"
OUTPUT_PATH = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\Lingering\combined_filtered.csv"
MIN_COUNT = 3  # minimum participants per video to keep

# =====================================
# LOAD AND COMBINE ALL FILES
# =====================================
all_data = []
for file in os.listdir(LINGER_DIR):
    if file.endswith("_linger.csv"):
        df = pd.read_csv(os.path.join(LINGER_DIR, file))
        all_data.append(df)

if not all_data:
    raise FileNotFoundError("No _linger.csv files found in directory.")

data = pd.concat(all_data, ignore_index=True)

# Standardize types
data["ParticipantID"] = data["ParticipantID"].astype(str)
data["VideoName"] = data["VideoName"].astype(str)
data["Response"] = pd.to_numeric(data["Response"], errors="coerce")

# =====================================
# FILTER VIDEOS WITH AT LEAST MIN_COUNT RESPONSES
# =====================================
counts = data["VideoName"].value_counts()
keep_videos = counts[counts >= MIN_COUNT].index
filtered = data[data["VideoName"].isin(keep_videos)]

excluded = sorted(set(data["VideoName"]) - set(keep_videos))
print(f"Excluded (n < {MIN_COUNT}): {excluded if excluded else 'None'}")
print(f"Kept {len(filtered)} rows from {len(keep_videos)} videos.")

# =====================================
# SAVE COMBINED FILE
# =====================================
filtered.to_csv(OUTPUT_PATH, index=False)
print(f"Combined filtered file saved to: {OUTPUT_PATH}")
