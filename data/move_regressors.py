import os
import shutil

# ------------------
# CONFIG
# ------------------
REGRESSOR_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\regressors"

# ------------------
# HELPERS
# ------------------
def get_video_name(filename: str) -> str:
    """
    Extract video base name from regressor filename,
    removing '_6m' if present.

    Examples:
      12_years_6m_visual_cosdiff.txt -> 12_years
      12_years_boundary_density.txt  -> 12_years
    """
    name = os.path.splitext(filename)[0]

    # remove _6m anywhere in the base name
    name = name.replace("_6m", "")

    known_suffixes = [
        "_visual_cosdiff",
        "_audio_cosdiff",
        "_semantic_cosdiff",
        "_boundary_density",
    ]

    for suf in known_suffixes:
        if name.endswith(suf):
            return name[: -len(suf)]

    # fallback
    return name

# ------------------
# RUN
# ------------------
for fname in os.listdir(REGRESSOR_DIR):
    if not fname.endswith(".txt"):
        continue

    video = get_video_name(fname)
    video_dir = os.path.join(REGRESSOR_DIR, video)
    os.makedirs(video_dir, exist_ok=True)

    src = os.path.join(REGRESSOR_DIR, fname)
    dst = os.path.join(video_dir, fname)

    shutil.move(src, dst)
    print(f"Moved {fname} -> {video_dir}")
