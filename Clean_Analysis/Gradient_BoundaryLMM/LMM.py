import pandas as pd
import statsmodels.formula.api as smf

# Path to the merged dataset
data = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\gradient_coords\Full_Dataset\Full_Dataset_coords_with_KDE.csv"

# Load data
df = pd.read_csv(data)

# Replace missing density values at the end of each video with zero
df["BoundaryDensity"] = df["BoundaryDensity"].fillna(0)

# Drop rows that still contain missing values in other columns
df = df.dropna()

# Gradient column names
grad_cols = [f"gradient_{i}" for i in range(1, 6)]

# Z score gradients within each video
for col in grad_cols:
    df[col + "_z"] = df.groupby("VideoName")[col].transform(
        lambda x: (x - x.mean()) / x.std(ddof=0)
    )

# Z score boundary density within each video
df["BoundaryDensity_z"] = df.groupby("VideoName")["BoundaryDensity"].transform(
    lambda x: (x - x.mean()) / x.std(ddof=0)
)

# LMM formula
formula = (
    "BoundaryDensity_z ~ gradient_1_z + gradient_2_z + "
    "gradient_3_z + gradient_4_z + gradient_5_z"
)

# Random intercept for each video
model = smf.mixedlm(
    formula=formula,
    data=df,
    groups=df["VideoName"],
    re_formula="1"
)

# Fit the model
res = model.fit(method="lbfgs", maxiter=500)

# Show results
print(res.summary())
