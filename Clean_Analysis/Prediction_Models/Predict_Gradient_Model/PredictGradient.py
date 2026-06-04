import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import os

# -----------------------------------------------------------
# Load dataset
# -----------------------------------------------------------

master_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords_with_KDE_PCA.csv"
df = pd.read_csv(master_path)

# -----------------------------------------------------------
# Define predictors and targets
# -----------------------------------------------------------

grad_cols = [f"gradient_{i}" for i in range(1, 6)]
pca_cols = [f"PCA_{i}" for i in range(1, 6)]

predictor_cols = pca_cols + ["BoundaryDensity"]

df_model = df.dropna(subset=grad_cols + predictor_cols)

X = df_model[predictor_cols]

# -----------------------------------------------------------
# Z score predictors
# -----------------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------------------------------------
# Train one model per gradient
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

    results.append({
        "Gradient": grad,
        "RMSE": rmse,
        "R2": r2
    })

    for feat, imp in zip(predictor_cols, fi):
        importances.append({
            "Gradient": grad,
            "Feature": feat,
            "Importance": imp
        })

# Convert to DataFrames
df_results = pd.DataFrame(results)
df_importances = pd.DataFrame(importances)

# -----------------------------------------------------------
# Save to CSV
# -----------------------------------------------------------

out_dir = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\Clean_Analysis\Prediction_Models\Predict_Gradient_Model"
os.makedirs(out_dir, exist_ok=True)

results_path = os.path.join(out_dir, "gradient_prediction_metrics.csv")
importances_path = os.path.join(out_dir, "gradient_prediction_feature_importances.csv")

df_results.to_csv(results_path, index=False)
df_importances.to_csv(importances_path, index=False)

print("Saved metrics to:", results_path)
print("Saved feature importances to:", importances_path)

# -----------------------------------------------------------
# Print to console
# -----------------------------------------------------------

print("\n=== Summary Metrics ===\n")
print(df_results)

print("\n=== Feature Importances ===\n")
print(df_importances)
