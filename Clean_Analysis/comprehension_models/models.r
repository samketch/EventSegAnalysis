# Load packages
library(lme4)
library(lmerTest)
library(dplyr)
library(readr)
library(broom.mixed)

# ==========================================================
# Load interpolated dataset
# ==========================================================
data_path <- "C:\\Users\\Sam\\Documents\\GitHub\\FriendsAnalysis\\data\\Interpolated_PCA_KDE_timecourse.csv"
df <- read_csv(data_path)

# ==========================================================
# Handle KDE values
# ==========================================================
df$KDE_density[is.na(df$KDE_density)] <- 0

# Z score KDE within each video
df <- df %>%
  group_by(VideoName) %>%
  mutate(KDE_density = as.numeric(scale(KDE_density))) %>%
  ungroup()

# ==========================================================
# Probe spacing
# ==========================================================
df <- df %>%
  mutate(
    ProbeSpacing = case_when(
      grepl("c4", VideoName, ignore.case = TRUE) ~ 15,
      grepl("lms", VideoName, ignore.case = TRUE) ~ 15,
      grepl("summer", VideoName, ignore.case = TRUE) ~ 15,
      TRUE ~ 10
    )
  )

df <- df %>%
  arrange(idno, VideoName, Time) %>%
  group_by(idno, VideoName) %>%
  mutate(
    RowIndex = row_number(),
    ProbeWindow = ceiling(RowIndex / ProbeSpacing)
  ) %>%
  ungroup()

# ==========================================================
# Output directory
# ==========================================================
output_dir <- "C:\\Users\\Sam\\Documents\\GitHub\\FriendsAnalysis\\Analysis\\mixedmodels\\Boundary_models"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
setwd(output_dir)

# ==========================================================
# Helper function: write each model to TXT
# ==========================================================
write_model_txt <- function(model, filename) {
  sink(filename)
  cat("MODEL SUMMARY\n\n")
  print(summary(model))

  cat("\n\nFIXED EFFECTS WITH HOLM AND BONFERRONI CORRECTIONS\n\n")
  fx <- tidy(model, effects = "fixed")
  fx$p_holm <- p.adjust(fx$p.value, method = "holm")
  fx$p_bonf <- p.adjust(fx$p.value, method = "bonferroni")
  print(fx)

  cat("\n\nVARIANCE COMPONENTS\n\n")
  print(VarCorr(model))
  sink()
}

# ==========================================================
# MODEL 1
# ==========================================================
model1 <- lmer(
  KDE_density ~ PCA_1 + PCA_2 + PCA_3 + PCA_4 + (1 | idno),
  data = df
)

write_model_txt(model1, "model1_PCA_only.txt")

# ==========================================================
# MODEL 2
# ==========================================================
model2 <- lmer(
  KDE_density ~ 
    PCA_1 * watched_before +
    PCA_2 * watched_before +
    PCA_3 * watched_before +
    PCA_4 * watched_before +
    correct_per_run +
    (1 | idno),
  data = df
)

write_model_txt(model2, "model2_PCA_x_seen.txt")

# ==========================================================
# MODEL 3
# ==========================================================
model3 <- lmer(
  KDE_density ~ PCA_1 + PCA_2 + PCA_3 + PCA_4 + correct_per_run +
    (1 | idno) + (1 | watched_before) + (1 | VideoName),
  data = df
)

write_model_txt(model3, "model3_random_seen_video.txt")

model4 <- lmer(
  KDE_density ~ watched_before*PCA_1 + watched_before*PCA_2 + watched_before*PCA_3 + watched_before*PCA_4 +
    (1 | idno) + (1 | VideoName),
  data = df
)

write_model_txt(model4, "model4_correct_per_run_watched_before.txt")

# ==========================================================
# Combined summary file
# ==========================================================
sink("all_models_summary.txt")

cat("MODEL 1: PCA only\n\n")
print(summary(model1))
cat("\n\n----------------------------------------\n\n")

cat("MODEL 2: PCA with seen interactions\n\n")
print(summary(model2))
cat("\n\n----------------------------------------\n\n")

cat("MODEL 3: PCA with seen and video as random effects\n\n")
print(summary(model3))
cat("\n\n----------------------------------------\n\n")

sink()

print("All model TXT files, including combined summary, have been saved.")
