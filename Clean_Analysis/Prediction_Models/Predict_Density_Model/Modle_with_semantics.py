import pandas as pd
import numpy as np
import glob
import os

# master dataset with gradients, PCA, density
df_master = pd.read_csv(r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Interpolated_Gradient_PCA_KDE_timecourse.csv")

# directory with semantic embedding files
SEM_DIR = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Semantics"

# load all semantic files
sem_files = glob.glob(os.path.join(SEM_DIR, "*_aligned_semantic.csv"))

sem_list = []

# Map file names to video codes
name_map = {
    "12_years": "12 years_6m.mp4",
    "backToFuture": "back to the future_6m.mp4",
    "pulpFiction": "pulp_fiction_6m.mp4",
    "shawshank": "shawshank clip_6m.mp4",
    "prestige": "the_prestige_6m.mp4",
    "500Days": "Movie Task-summer",
    "lms": "Movie Task-lms",
    "c4": "Movie Task-c4"
}

for f in sem_files:
    df = pd.read_csv(f)
    base = os.path.basename(f).replace("_aligned_semantic.csv", "")

    # map base to video name
    for k, v in name_map.items():
        if k in base:
            df["VideoName"] = v
    
    df["Run_time"] = df["time"].round().astype(int)

    sem_list.append(df[["VideoName", "Run_time", "similarity_prev"]])

df_sem = pd.concat(sem_list, ignore_index=True)

# merge into master dataset
df_merged = pd.merge(
    df_master,
    df_sem,
    on=["VideoName", "Run_time"],
    how="left"
)

df_merged.to_csv(r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Semantics\Full_Dataset_with_semantics.csv", index=False)


from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Semantics\Full_Dataset_with_semantics.csv")
df = df.dropna(subset=["PCA_1", "gradient_1", "similarity_prev"])

pca_cols = ["PCA_1","PCA_2","PCA_3","PCA_4","PCA_5"]
grad_cols = ["gradient_1","gradient_2","gradient_3","gradient_4","gradient_5"]

df["dominant_pca"] = df[pca_cols].values.argmax(axis=1) + 1

X = df[grad_cols + ["KDE_density", "similarity_prev"]]
y = df["dominant_pca"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

rf = RandomForestClassifier(n_estimators=400, class_weight="balanced")
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

