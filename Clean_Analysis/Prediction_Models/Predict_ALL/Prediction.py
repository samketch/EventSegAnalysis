import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# =====================================================
# Load merged master dataset
# =====================================================

master_file = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_with_KDE_PCA_Semantics.csv"
df = pd.read_csv(master_file)

# Identify columns
pca_cols = [f"PCA_{i}" for i in range(1, 6)]
grad_cols = [f"gradient_{i}" for i in range(1, 6)]
sem_cols = [c for c in df.columns if c.startswith("embed_")]
dist_col = ["SemanticDistPrev"]
kde_col = ["BoundaryDensity"]

# Drop missing values across all features
df = df.dropna(subset=pca_cols + grad_cols + sem_cols + kde_col + dist_col)

print("Dataset loaded with shape:", df.shape)


# -----------------------------------------------------
# Helper function to run and save a model
# -----------------------------------------------------

def run_model(target_name, predictors, df, out_df):
    X = df[predictors]
    y = df[target_name]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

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

    importances = model.feature_importances_

    out_df.append({
        "Target": target_name,
        "RMSE": rmse,
        "R2": r2,
        "Importances": pd.DataFrame({
            "Feature": predictors,
            "Importance": importances
        }).sort_values("Importance", ascending=False)
    })

    print(f"\n--- Results for {target_name} ---")
    print("RMSE:", rmse)
    print("R2:", r2)
    print("Top Features:")
    print(out_df[-1]["Importances"].head(10))


# -----------------------------------------------------
# Containers for results
# -----------------------------------------------------

results = []

# =====================================================
# 1. Predict PCA scores
# =====================================================

predictors_for_PCA = grad_cols + kde_col + sem_cols + dist_col

for p in pca_cols:
    run_model(p, predictors_for_PCA, df, results)

# =====================================================
# 2. Predict Gradient scores
# =====================================================

predictors_for_grads = pca_cols + kde_col + sem_cols + dist_col

for g in grad_cols:
    run_model(g, predictors_for_grads, df, results)

# =====================================================
# 3. Predict Boundary Density
# =====================================================

predictors_for_kde = pca_cols + grad_cols + sem_cols + dist_col

run_model("BoundaryDensity", predictors_for_kde, df, results)


# =====================================================
# Save all results to CSV
# =====================================================

summary_rows = []
importance_rows = []

for item in results:
    summary_rows.append({
        "Target": item["Target"],
        "RMSE": item["RMSE"],
        "R2": item["R2"]
    })

    imp_df = item["Importances"].copy()
    imp_df["Target"] = item["Target"]
    importance_rows.append(imp_df)

summary_df = pd.DataFrame(summary_rows)
importance_df = pd.concat(importance_rows, ignore_index=True)

out_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\Prediction_Models\Predict_ALL\Prediction_Results"
os.makedirs(out_dir, exist_ok=True)

summary_df.to_csv(os.path.join(out_dir, "Prediction_Summary.csv"), index=False)
importance_df.to_csv(os.path.join(out_dir, "Feature_Importances.csv"), index=False)

print("\nSaved summary and feature importances to:", out_dir)
