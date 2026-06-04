import os
import torch
import torchaudio
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# List of audio files
vids = [
    "12_years.wav",
    "500Days.wav",
    "lms.wav",
    "pulpFiction.wav",
    "shawshank.wav",
    "backToFuture.wav",
    "prestige.wav",
    "c4.wav"
]

# Folder containing your wav files
audio_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Audio_Embeddings\files"
out_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Audio_Embeddings\outputs"
os.makedirs(out_dir, exist_ok=True)

# Load Wav2Vec2 model and settings
bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
model = bundle.get_model().to(device)
target_sr = bundle.sample_rate

print("Using device:", device)
print("Model:", model.__class__.__name__)


def extract_embeddings_in_chunks(path, chunk_sec=10):
    # Load audio
    waveform, sr = torchaudio.load(path)

    # Ensure correct sample rate
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    waveform = waveform.to(device)

    n_samples = waveform.shape[1]
    chunk_size = chunk_sec * target_sr

    min_samples = 400  # required to avoid conv errors
    all_embeddings = []

    with torch.inference_mode():
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            chunk = waveform[:, start:end]

            # skip chunks that are too small for the conv encoder
            if chunk.shape[1] < min_samples:
                continue

            # extract wav2vec2 features
            feats, _ = model.extract_features(chunk)
            last_layer = feats[-1].cpu()

            # Force shape into [time, dim]
            if last_layer.dim() == 3:       # [batch, time, dim] or [batch, dim, time]
                last_layer = last_layer[0]

            # If model returns [dim, time], transpose
            if last_layer.shape[0] == 768 and last_layer.shape[1] != 768:
                last_layer = last_layer.transpose(0, 1)

            # If model returns [1, dim] or [dim, 1], flatten
            last_layer = last_layer.reshape(-1, 768)


            # skip collapsed segments
            if last_layer.shape[0] < 2:
                continue

            all_embeddings.append(last_layer)

    # Concatenate along time, dropping any invalid segments
    valid_segments = [x for x in all_embeddings if x.shape[0] > 1]

    if len(valid_segments) == 0:
        raise ValueError("No valid audio segments were extracted.")

    return torch.cat(valid_segments, dim=0)



# Process each audio file
for vid in vids:
    print("\nProcessing:", vid)
    path = os.path.join(audio_dir, vid)

    embeddings = extract_embeddings_in_chunks(path, chunk_sec=10)
    print("Embedding shape:", embeddings.shape)

    out_path = os.path.join(out_dir, vid.replace(".wav", "_wav2vec2.npy"))
    np.save(out_path, embeddings.numpy())

    print("Saved to:", out_path)
