import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy.signal import find_peaks

# =========================
# Configuration
# =========================
KDE_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Archive\processed\EventSeg\KDE\KDE_Results"
OUTPUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Archive\processed\EventSeg\KDE\KDE_Graphs"
PERCENTILE_CUTOFF = 90  # threshold for consensus peaks
# =========================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- Formatter for mm:ss ----
def seconds_to_mmss(x, pos):
    minutes = int(x // 60)
    seconds = int(x % 60)
    return f"{minutes:02d}:{seconds:02d}"

time_formatter = FuncFormatter(seconds_to_mmss)

# ---- Video name mapping ----
def map_video_name(video_name):
    safe_name = video_name.replace(".mp4", "")
    if safe_name == "12_years":
        return "12 years_6m.mp4"
    elif safe_name == "500Days":
        return "Movie Task-summer"
    elif safe_name == "backToFuture":
        return "back to the future_6m.mp4"
    elif safe_name == "c4":
        return "Movie Task-c4"
    elif safe_name == "lms":
        return "Movie Task-lms"
    elif safe_name == "prestige":
        return "the_prestige_6m.mp4"
    elif safe_name == "pulpFiction":
        return "pulp_fiction_6m.mp4"
    elif safe_name == "shawshank":
        return "shawshank clip_6m.mp4"
    else:
        return video_name

# ---- Iterate through KDE files ----
for file in os.listdir(KDE_DIR):
    if not file.lower().endswith(".csv"):
        continue

    video = os.path.splitext(file)[0]
    path = os.path.join(KDE_DIR, file)
    canonical_name = map_video_name(video)
    print(f"Processing: {canonical_name}")

    # Load KDE data
    df = pd.read_csv(path)
    # Adjust column names if necessary
    if "Time(s)" in df.columns and "BoundaryDensity" in df.columns:
        times = df["Time(s)"].values
        density = df["BoundaryDensity"].values
    elif "Run_time" in df.columns and "mean_KDE" in df.columns:
        times = df["Run_time"].values
        density = df["mean_KDE"].values
    else:
        print(f"Skipping {file} (missing Time/Density columns)")
        continue

    # Determine cutoff and peaks
    cutoff = np.percentile(density, PERCENTILE_CUTOFF)
    peaks, _ = find_peaks(density, height=cutoff)

    # Determine video duration based on name
    if "500Days" in video or "summer" in canonical_name:
        video_duration = 11 * 60
    elif "lms" in video:
        video_duration = 11 * 60
    elif "c4" in video:
        video_duration = 11 * 60
    else:
        video_duration = 6 * 60

    # ---- Plot KDE ----
    plt.figure(figsize=(14.5, 4.5))
    plt.plot(times, density, color="steelblue", label="KDE density")
    plt.axhline(cutoff, color="black", linestyle="--", label=f"{PERCENTILE_CUTOFF}th percentile")
    plt.scatter(times[peaks], density[peaks], color="darkorange", zorder=5, label="Consensus peaks")

    plt.xlabel("Time (mm:ss)")
    plt.ylabel("Boundary Density", size=14, weight="bold")
    plt.title(f"Kernel Density Timecourse", size = 14, weight="bold")
    plt.legend(loc="upper right", fontsize='small', markerscale=0.5)
    plt.grid(False)

    # Apply mm:ss formatting
    ax = plt.gca()
    ax.xaxis.set_major_formatter(time_formatter)
    ax.xaxis.set_major_locator(MultipleLocator(60))
    ax.set_xlim(-59.9, video_duration + 59.9)
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()

    # Save plot
    safe = canonical_name.replace(".mp4", "").replace(" ", "_")
    out_path = os.path.join(OUTPUT_DIR, f"{safe}_kde.png")
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"✅ Saved: {out_path}")

print("\nAll KDE plots generated successfully.")

