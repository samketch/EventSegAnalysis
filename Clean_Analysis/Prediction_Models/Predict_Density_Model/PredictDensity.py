import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# -----------------------------------------------------------
# Load TR level dataset that already includes PCA and gradients
# -----------------------------------------------------------

master_path = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords_with_KDE_PCA.csv"
df = pd.read_csv(master_path)

# -----------------------------------------------------------
# Prepare features for regression
# -----------------------------------------------------------

grad_cols = [f"gradient_{i}" for i in range(1, 6)]
pca_cols = [f"PCA_{i}" for i in range(1, 6)]

feature_cols = grad_cols + pca_cols

target_col = "BoundaryDensity"

# Drop missing rows
df_model = df.dropna(subset=feature_cols + [target_col])

X = df_model[feature_cols]
y = df_model[target_col]

# -----------------------------------------------------------
# Train test split
# -----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Z score the input predictors only
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------------------------------------
# Random Forest Regression
# -----------------------------------------------------------

reg = RandomForestRegressor(
    n_estimators=400,
    random_state=42
)
reg.fit(X_train, y_train)

y_pred = reg.predict(X_test)

# -----------------------------------------------------------
# Evaluate regression
# -----------------------------------------------------------

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n=== Random Forest Regression Results ===")
print("RMSE:", rmse)
print("R2:", r2)

# Optional: print feature importance
feature_importance = pd.DataFrame({
    "feature": feature_cols,
    "importance": reg.feature_importances_
}).sort_values("importance", ascending=False)

print("\nFeature Importances:")
print(feature_importance)
