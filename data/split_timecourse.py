import pandas as pd

# Load the file
file_path = r"C:\Users\Sam\Documents\GitHub\Friends-Battery\Analysis\PCA_results\new_4_comp\PCA_master_with_scores.csv"
df = pd.read_csv(file_path)

# Split based on whether Task_name contains "_fmri"
df_fmri = df[df["Task_name"].str.contains("_fmri", na=False)]
df_non_fmri = df[~df["Task_name"].str.contains("_fmri", na=False)]

# Save the two files
df_fmri.to_csv(r"C:\Users\Sam\Documents\GitHub\Friends-Battery\Analysis\PCA_results\new_4_comp\PCA_master_with_scores_fmri.csv", index=False)
df_non_fmri.to_csv(r"C:\Users\Sam\Documents\GitHub\Friends-Battery\Analysis\PCA_results\new_4_comp\PCA_master_with_scores_nonfmri.csv", index=False)

print("Done.")