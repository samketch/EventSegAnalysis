import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier

# -----------------------------------------------------------
# Load main TR level dataset
# -----------------------------------------------------------

master_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords_with_KDE_PCA.csv"
df = pd.read_csv(master_path)

# -----------------------------------------------------------
# Load consensus boundaries
# -----------------------------------------------------------

consensus_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\all_videos_consensus_boundaries.csv"
df_bound = pd.read_csv(consensus_path)

# Make integer times
df_bound["Run_time"] = df_bound["Run_time"].astype(int)

# -----------------------------------------------------------
# Create boundary flag with optional +-1 second tolerance
# -----------------------------------------------------------

# Create expanded boundary set
expanded = []
for _, row in df_bound.iterrows():
    vid = row["VideoName"]
    t = int(row["Run_time"])
    expanded.append((vid, t))
    expanded.append((vid, t - 2))
    expanded.append((vid, t + 2))

df_expanded = pd.DataFrame(expanded, columns=["VideoName", "Run_time"])
df_expanded["BoundaryFlag"] = 2

# Merge into master
df = df.merge(df_expanded, on=["VideoName", "Run_time"], how="left")

# Fill missing with zero
df["BoundaryFlag"] = df["BoundaryFlag"].fillna(0).astype(int)

# -----------------------------------------------------------
# Prepare model features
# -----------------------------------------------------------

grad_cols = [f"gradient_{i}" for i in range(1, 6)]
pca_cols = [f"PCA_{i}" for i in range(1, 6)]

feature_cols = grad_cols + pca_cols + ["BoundaryDensity"]

# Drop missing values
df_model = df.dropna(subset=feature_cols)

X = df_model[feature_cols]
y = df_model["BoundaryFlag"]

# -----------------------------------------------------------
# Train test split
# -----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Z score continuous features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------------------------------------
# Train model (Random Forest)
# -----------------------------------------------------------

rf = RandomForestClassifier(
    n_estimators=400,
    class_weight="balanced",
    random_state=42
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)

# -----------------------------------------------------------
# Evaluate
# -----------------------------------------------------------

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
