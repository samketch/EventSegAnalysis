import pandas as pd
import os

# =========================
# FOLDER CONTAINING FILES
# =========================

folder_path = r"C:\Users\Sam\Downloads\Elife_data (1)\Mapping patterns of thought onto brain activity during movie-watching Data and Scripts\For Data Sharing\Data files\Timecourse data\Gradient_timecourse_bymovie"

output_file = os.path.join(folder_path, "master_gradient_timecourse.csv")

# =========================
# LOAD AND COMBINE FILES
# =========================

all_dfs = []

for filename in os.listdir(folder_path):
    
    # Skip temporary Excel files
    if filename.startswith("~$"):
        continue
    
    if filename.endswith(".xlsx"):
        
        file_path = os.path.join(folder_path, filename)
        
        # Extract task name (before first underscore)
        task_name = filename.split("_")[0]
        
        # Load file
        df = pd.read_excel(file_path)
        
        # Add task_name column
        df["task_name"] = task_name
        
        all_dfs.append(df)

# Concatenate all movies
master_df = pd.concat(all_dfs, ignore_index=True)

# Save as CSV
master_df.to_csv(output_file, index=False)

print("Master file created:")
print(output_file)
print(f"Total rows: {len(master_df)}")


import pandas as pd
import os

# =========================
# EDIT PATHS IF NEEDED
# =========================
grad_folder = r"C:\Users\Sam\Downloads\Elife_data (1)\Mapping patterns of thought onto brain activity during movie-watching Data and Scripts\For Data Sharing\Data files\Timecourse data\Gradient_timecourse_bymovie"
master_grad_file = os.path.join(grad_folder, "master_gradient_timecourse.csv")

kde_file = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\all_videos_kde_timeseries.csv"

output_file = os.path.join(grad_folder, "master_gradient_timecourse_with_boundarydensity.csv")

# Gradient task labels -> KDE task labels
GRAD_TASK_REMAP = {"500days": "Movie Task-summer", "c4": "Movie Task-c4", "lms": "Movie Task-lms"}

# =========================
# LOAD MASTER GRADIENTS
# =========================
grad_df = pd.read_csv(master_grad_file)

if "task_name" not in grad_df.columns:
    raise ValueError("master_gradient_timecourse.csv is missing 'task_name'.")

grad_df["task_name"] = grad_df["task_name"].replace(GRAD_TASK_REMAP)

print(grad_df["task_name"])


# Create TR index per task if it doesn't exist
if "TR" not in grad_df.columns:
    grad_df = grad_df.sort_values(["task_name"]).copy()
    grad_df["TR"] = grad_df.groupby("task_name").cumcount().astype(int)

# TR=1s, start at 0s
grad_df["t_sec"] = grad_df["TR"].astype(int)

# =========================
# LOAD KDE AND FILTER
# =========================
kde_df = pd.read_csv(kde_file)

required = {"Run_time", "BoundaryDensity", "VideoName"}
missing = required - set(kde_df.columns)
if missing:
    raise ValueError(f"KDE file missing columns: {missing}")

# Keep only the three tasks
kde_df["task_name"] = kde_df["VideoName"]


print(kde_df)

kde_df = kde_df[kde_df["task_name"].isin(["Movie Task-summer", "Movie Task-c4", "Movie Task-lms"])].copy()
kde_df["t_sec"] = pd.to_numeric(kde_df["Run_time"], errors="coerce").astype("Int64")
kde_df = kde_df.dropna(subset=["t_sec", "BoundaryDensity", "task_name"])
kde_df["t_sec"] = kde_df["t_sec"].astype(float)



# If duplicates exist at same second, average them
kde_df = kde_df.groupby(["task_name", "t_sec"], as_index=False)["BoundaryDensity"].mean()

# =========================
# EXACT MERGE
# =========================
merged = pd.merge(
    grad_df,
    kde_df[["task_name", "t_sec", "BoundaryDensity"]],
    on=["task_name", "t_sec"],
    how="left"
)

merged.to_csv(output_file, index=False)

print("Saved:", output_file)
print("Total rows:", len(merged))
print("BoundaryDensity matched rows:", merged["BoundaryDensity"].notna().sum())