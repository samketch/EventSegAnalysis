import os
import re
from collections import defaultdict

# Path to your folder
base_dir = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\raw\free_association"

# Get all .csv files
files = [f for f in os.listdir(base_dir) if f.endswith(".csv")]

# Sort so the earliest one per participant comes first
files.sort()

# Track how many files we've seen for each participant
count_dict = defaultdict(int)

for filename in files:
    # Extract participant ID (e.g., 002 from "002_freeAssoc_20251027_100912.csv")
    match = re.match(r"(\d+)_freeAssoc_(\d{8}_\d+)\.csv", filename)
    if not match:
        continue

    participant = match.group(1)
    datepart = match.group(2)

    count_dict[participant] += 1
    label = "pre" if count_dict[participant] == 1 else "post"

    new_name = f"{participant}_freeAssoc_{label}_{datepart}.csv"
    old_path = os.path.join(base_dir, filename)
    new_path = os.path.join(base_dir, new_name)

    os.rename(old_path, new_path)
    print(f"Renamed: {filename} → {new_name}")
