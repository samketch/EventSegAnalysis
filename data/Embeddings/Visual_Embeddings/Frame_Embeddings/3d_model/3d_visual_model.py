import os
import cv2
import torch
import subprocess
from fractions import Fraction
import numpy as np
import pandas as pd
import torch.nn as nn
from torchvision import models, transforms
from sklearn.metrics.pairwise import cosine_similarity
from torchvision.io.video import read_video
from torchvision.models.video import r3d_18, R3D_18_Weights

VIDEO_DIR = r"C:\Users\Sam\Documents\GitHub\Event-Segmentation-Battery\Tasks\taskScripts\resources\Movie_Task\videos"
OUTPUT_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\3d_model\outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLIP_FRAMES = 16 
SAMPLE_RATE_SEC = 1.0 

VIDEOS = [
    f for f in os.listdir(VIDEO_DIR)
    if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    and f.lower() != "practice_clip.mp4"
]


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = models.video.r3d_18(weights=R3D_18_Weights.DEFAULT)
print(model)
model.fc = nn.Identity()
model = model.to(device)
model.eval()


preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.43216, 0.394666, 0.37645],
        std=[0.22803, 0.22145, 0.216989],
    ),
])

def get_fps_ffprobe(video_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=avg_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return float(Fraction(out))

def grab_clip(cap, start_frame, n_frames):
    frames = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    for _ in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    return frames


def extract_features(clip_tensor):
    with torch.no_grad():
        feats = model(clip_tensor)
        return feats.squeeze().cpu().numpy()


for vid in VIDEOS:
    print(f"\nProcessing: {vid}")
    video_path = os.path.join(VIDEO_DIR, vid)

    fps = get_fps_ffprobe(video_path)
    cap = cv2.VideoCapture(video_path)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps

    sample_times = np.arange(0, duration, SAMPLE_RATE_SEC)

    all_embeddings = []
    all_times = []

    for t in sample_times:
        start_frame = int(round(t * fps))
        clip = grab_clip(cap, start_frame, CLIP_FRAMES)
        if clip is None:
            continue

        clip_frames = [preprocess(f) for f in clip]
        clip_tensor = torch.stack(clip_frames, dim=1).unsqueeze(0).to(device)

        feat = extract_features(clip_tensor)
        all_embeddings.append(feat)
        all_times.append(t)

    cap.release()

    df = pd.DataFrame(all_embeddings)
    df.insert(0, "Time(s)", all_times)

    out_csv = os.path.join(
        OUTPUT_DIR,
        f"{os.path.splitext(vid)[0]}_embeddings.csv",
    )
    df.to_csv(out_csv, index=False)
    print(f"Saved embeddings: {out_csv}")

    diffs = []
    for i in range(len(all_embeddings) - 1):
        sim = cosine_similarity(
            [all_embeddings[i]],
            [all_embeddings[i + 1]],
        )[0, 0]
        diffs.append(1 - sim)
    diffs.append(np.nan)

    df_change = pd.DataFrame({
        "Time(s)": all_times,
        "VisualChange": diffs,
    })

    out_change = os.path.join(
        OUTPUT_DIR,
        f"{os.path.splitext(vid)[0]}_visualchange.csv",
    )
    df_change.to_csv(out_change, index=False)
    print(f"Saved visual change: {out_change}")

print("done")
