import os
import glob
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import re


# ---------------- CONFIG ----------------
FREE_ASSOC_DIR = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\raw\free_association"
SEMANTIC_DIR   = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\data\processed\Semantics"
OUTPUT_PATH    = r"C:\Users\Smallwood Lab\EventSegmentationAnalysis\analysis\FreeAssociation\lingering_miniLM.csv"
MODEL_NAME     = "all-MiniLM-L6-v2"
# ----------------------------------------

# Load model once
model = SentenceTransformer(MODEL_NAME)


def get_video_embedding(video_name):
    """Load mean embedding from *_aligned_semantic.csv for that movie."""
    path = os.path.join(SEMANTIC_DIR, f"{video_name.replace('.mp4','')}_aligned_semantic.csv")
    df = pd.read_csv(path)

    # Detect the column containing the embeddings
    emb_col = [c for c in df.columns if 'embedding' in c.lower()][0]

    def parse_vector(s):
        if isinstance(s, str):
            # Remove brackets and split on whitespace
            s = re.sub(r'[\[\]]', '', s)
            parts = re.split(r'\s+', s.strip())
            try:
                return np.array([float(x) for x in parts if x != ''])
            except ValueError:
                return np.nan
        return np.nan

    df['parsed'] = df[emb_col].apply(parse_vector)
    vecs = np.stack(df['parsed'].dropna().values)
    mean_vec = np.mean(vecs, axis=0)
    return mean_vec.reshape(1, -1)


def mean_similarity_to_video(words, video_emb):
    if len(words) == 0:
        return np.nan
    embs = model.encode(words)
    sims = cosine_similarity(embs, video_emb)
    return float(np.mean(sims))

# Find participants with both pre and post
files = glob.glob(os.path.join(FREE_ASSOC_DIR, "*_freeAssoc_*.csv"))
pids = sorted(set(os.path.basename(f).split("_")[0] for f in files))
results = []

for pid in pids:
    pre = glob.glob(os.path.join(FREE_ASSOC_DIR, f"{pid}_freeAssoc_pre_*.csv"))
    post = glob.glob(os.path.join(FREE_ASSOC_DIR, f"{pid}_freeAssoc_post_*.csv"))
    if not pre or not post:
        continue
    pre_df = pd.read_csv(pre[0])
    post_df = pd.read_csv(post[0])
    video = pre_df["VideoName"].iloc[0]
    try:
        video_emb = get_video_embedding(video)
    except FileNotFoundError:
        print(f"No semantic embedding found for {video}, skipping.")
        continue

    pre_words = pre_df["Response"].dropna().tolist()
    post_words = post_df["Response"].dropna().tolist()

    pre_sim  = mean_similarity_to_video(pre_words, video_emb)
    post_sim = mean_similarity_to_video(post_words, video_emb)
    delta    = post_sim - pre_sim

    results.append({
        "participant_id": pid,
        "VideoName": video,
        "mean_pre_similarity": pre_sim,
        "mean_post_similarity": post_sim,
        "delta_similarity": delta
    })

out = pd.DataFrame(results)
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
out.to_csv(OUTPUT_PATH, index=False)
print(out)

# ===============================================================
#  Objective lingering: classify pre vs post from FA embeddings
# ===============================================================
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score
from tqdm import tqdm

print("\nRunning SVM classification (objective lingering)…")

# ---------------------------------------------------------------
# 1. Build one mean embedding per chain
# ---------------------------------------------------------------
chain_embeddings = []
labels = []     # 0 = pre, 1 = post
pids_all = []
videos = []

for pid in pids:
    pre = glob.glob(os.path.join(FREE_ASSOC_DIR, f"{pid}_freeAssoc_pre_*.csv"))
    post = glob.glob(os.path.join(FREE_ASSOC_DIR, f"{pid}_freeAssoc_post_*.csv"))
    if not pre or not post:
        continue

    pre_df = pd.read_csv(pre[0])
    post_df = pd.read_csv(post[0])
    video = pre_df["VideoName"].iloc[0]

    # Encode all words into vectors
    pre_words = pre_df["Response"].dropna().tolist()
    post_words = post_df["Response"].dropna().tolist()
    if len(pre_words) < 2 or len(post_words) < 2:
        continue

    pre_embs = model.encode(pre_words)
    post_embs = model.encode(post_words)

    # Average across words in each chain
    pre_mean = np.mean(pre_embs, axis=0)
    post_mean = np.mean(post_embs, axis=0)

    chain_embeddings.extend([pre_mean, post_mean])
    labels.extend([0, 1])
    pids_all.extend([pid, pid])
    videos.extend([video, video])

X = np.stack(chain_embeddings)
y = np.array(labels)
print(f"Total chains: {len(y)} ({len(set(pids_all))} participants)")

# ---------------------------------------------------------------
# 2. Leave-one-participant-out cross-validation
# ---------------------------------------------------------------
loo = LeaveOneOut()
accs = []
for train_idx, test_idx in loo.split(X, pids_all):
    # Train on all participants except one
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    clf = LinearSVC(max_iter=5000)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    accs.append(accuracy_score(y_test, y_pred))

empirical_acc = np.mean(accs)
print(f"Mean leave-one-participant-out accuracy: {empirical_acc:.3f}")

# ---------------------------------------------------------------
# 3. Permutation test (shuffle labels)
# ---------------------------------------------------------------
n_perm = 500
perm_accs = []
rng = np.random.default_rng(42)

for _ in tqdm(range(n_perm), desc="Permutations"):
    shuffled = y.copy()
    rng.shuffle(shuffled)
    perm_acc = []
    for train_idx, test_idx in loo.split(X, pids_all):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = shuffled[train_idx], shuffled[test_idx]
        clf = LinearSVC(max_iter=5000)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        perm_acc.append(accuracy_score(y_test, y_pred))
    perm_accs.append(np.mean(perm_acc))

perm_accs = np.array(perm_accs)
p_value = np.mean(perm_accs >= empirical_acc)
print(f"Permutation p-value: {p_value:.4f}")

# ---------------------------------------------------------------
# 4. Save results
# ---------------------------------------------------------------
svm_out = pd.DataFrame({
    "participant_id": pids_all,
    "VideoName": videos,
    "Label": y,
    "Accuracies": np.repeat(empirical_acc, len(y))
})
svm_out_path = OUTPUT_PATH.replace(".csv", "_SVM.csv")
svm_out.to_csv(svm_out_path, index=False)
print(f"SVM results saved to: {svm_out_path}")

