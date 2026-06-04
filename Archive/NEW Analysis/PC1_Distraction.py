import pandas as pd

df = pd.read_csv("data/Interpolated_Gradient_PCA_KDE_timecourse.csv")

# sort by subject, video, time
df = df.sort_values(["idno", "VideoName", "Run_time"])

# mark boundaries as high KDE moments (top 1 percent)
threshold = df["KDE_density"].quantile(0.90)
df["is_boundary"] = (df["KDE_density"] >= threshold).astype(int)


# compute lagged and lead values of gradient3
df["grad3_prev"] = df.groupby(["idno", "VideoName"])["gradient_3"].shift(1)
df["grad3_next"] = df.groupby(["idno", "VideoName"])["gradient_3"].shift(-1)

# only evaluate boundary rows
boundaries = df[df["is_boundary"] == 1].copy()

# compute averages
mean_prev = boundaries["grad3_prev"].mean()
mean_curr = boundaries["gradient_3"].mean()
mean_next = boundaries["grad3_next"].mean()

print("Average gradient 3 before boundary:", mean_prev)
print("Average gradient 3 at boundary:    ", mean_curr)
print("Average gradient 3 after boundary: ", mean_next)


import matplotlib.pyplot as plt

values = [mean_prev, mean_curr, mean_next]
labels = ["Before", "At boundary", "After"]

plt.plot(labels, values, marker="o")
plt.ylabel("Gradient 3 value")
plt.title("Gradient 3 trajectory around boundaries")
plt.tight_layout()
plt.show()


