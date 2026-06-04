from nilearn import plotting, image
import numpy as np
import os
import pandas as pd

CSV = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\NEW Analysis\Gradient_images\LMM_PCA_grad_betas.csv"
beta_df = pd.read_csv(CSV)
print(beta_df[beta_df["component"] == "PCA_1"])


pca = "PCA_5"
WD = os.getcwd()



from nilearn import plotting
from nilearn import datasets
import os
WD = os.getcwd()
image = os.path.join(WD, "NEW Analysis", "Gradient_images", f"DotProduct_{pca}.nii.gz")
gradient = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\NEW Analysis\View_Dot_Products\volume.313.1.nii"
image = plotting.plot_stat_map(image, cmap="cold_hot", display_mode="ortho")

plt_output = os.path.join(WD, "NEW Analysis", "Gradient_images", f"DotProduct_{pca}_plot.png")
image.savefig(plt_output)

