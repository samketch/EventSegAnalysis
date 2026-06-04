import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA

# -----------------------------------------------------------
# Paths
# -----------------------------------------------------------

master_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords_with_KDE_PCA.csv"
sem_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Semantics"
out_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\Prediction_Models\Predict_Gradient_Model\With_Semantics"
os.makedirs(out_dir, exist_ok=True)

# -----------------------------------------------------------
# Load main dataset
# -----------------------------------------------------------

df = pd.read_csv(master_path)

# -----------------------------------------------------------
# Load and merge semantic embeddings
# Each file is named like 12_years_aligned_semantic.csv
# -----------------------------------------------------------

semantic_files = {
    "12 years_6m.mp4": "12_years_aligned_semantic.csv",
    "Movie Task-summer": "500Days_aligned_semantic.csv",
    "shawshank clip_6m.mp4": "shawshank_aligned_semantic.csv",
    "the_prestige_6m.mp4": "prestige_aligned_semantic.csv",
    "back to the future_6m.mp4": "backToFuture_aligned_semantic.csv",
    "Movie Task-c4": "c4_aligned_semantic.csv",
    "Movie Task-lms": "lms_aligned_semantic.csv",
    "pulp_fiction_6m.mp4": "pulpfiction_aligned_semantic.csv"
}

semantic_list = []

for vid, file in semantic_files.items():
    path = os.path.join(sem_dir, file)
    if os.path.exists(path):
        sem = pd.read_csv(path)
        sem["VideoName"] = vid
        sem.rename(columns={"time": "Run_time"}, inplace=True)
        sem["Run_time"] = sem["Run_time"].astype(int)
        semantic_list.append(sem)
    else:
        print("Missing semantic file:", file)

df_sem = pd.concat(semantic_list, ignore_index=True)

# -----------------------------------------------------------
# Expand embedding column into numeric columns
# -----------------------------------------------------------

def parse_embedding(x):
    arr = x.strip("[]").split()
    return np.array(arr, dtype=float)

embed_array = np.vstack(df_sem["embedding"].apply(parse_embedding).values)
embed_df = pd.DataFrame(embed_array)
embed_df.columns = [f"embed_{i}" for i in range(embed_df.shape[1])]

df_sem = pd.concat([df_sem.reset_index(drop=True), embed_df], axis=1)
df_sem.drop(columns=["embedding"], inplace=True)

# -----------------------------------------------------------
# Merge semantics into master
# -----------------------------------------------------------

df = df.merge(df_sem, on=["VideoName", "Run_time"], how="left")

# -----------------------------------------------------------
# Reduce semantic embeddings with PCA
# -----------------------------------------------------------

embed_cols = [c for c in df.columns if c.startswith("embed_")]

# Drop rows without embeddings
df_embed = df.dropna(subset=embed_cols)

pca = PCA(n_components=10, random_state=42)
semantic_pca = pca.fit_transform(df_embed[embed_cols])

sem_pca_cols = [f"SemPC_{i+1}" for i in range(10)]
for i, col in enumerate(sem_pca_cols):
    df_embed[col] = semantic_pca[:, i]

# Replace rows in original df
df = df_embed.copy()

# -----------------------------------------------------------
# Prepare predictors and targets
# -----------------------------------------------------------

grad_cols = [f"gradient_{i}" for i in range(1, 6)]
pca_cols = [f"PCA_{i}" for i in range(1, 6)]
sem_pca_cols = sem_pca_cols

predictor_cols = pca_cols + ["BoundaryDensity"] + sem_pca_cols

df_model = df.dropna(subset=grad_cols + predictor_cols)
X = df_model[predictor_cols]

# Z score predictors
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------------------------------------
# Train one Random Forest per gradient
# -----------------------------------------------------------

results = []
importances = []

for grad in grad_cols:

    y = df_model[grad]

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.20, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=400,
        random_state=42
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    fi = model.feature_importances_

    results.append({"Gradient": grad, "RMSE": rmse, "R2": r2})

    for feat, imp in zip(predictor_cols, fi):
        importances.append({
            "Gradient": grad,
            "Feature": feat,
            "Importance": imp
        })

# -----------------------------------------------------------
# Save results to CSV
# -----------------------------------------------------------

results_path = os.path.join(out_dir, "gradient_prediction_with_semantic_metrics.csv")
importances_path = os.path.join(out_dir, "gradient_prediction_with_semantic_importances.csv")

pd.DataFrame(results).to_csv(results_path, index=False)
pd.DataFrame(importances).to_csv(importances_path, index=False)

print("Saved metrics to:", results_path)
print("Saved feature importances to:", importances_path)
