# ======================================================
# Libraries
# ======================================================
library(lme4)
library(lmerTest)
library(tidyverse)

# ======================================================
# Paths
# ======================================================
DATA_PATH <- "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\master_with_modality_change.csv"

OUT_TXT <- "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\Clean_Analysis\\modality_change\\mixed_models\\PCXModality_models_results.txt"

# ======================================================
# Load data
# ======================================================
df <- read.csv(DATA_PATH)

# ======================================================
# Setup
# ======================================================
df$idno <- factor(df$idno)
df$VideoName <- factor(df$VideoName)

# Center predictors for interaction stability
df <- df %>%
  mutate(
    VisualChange_z   = scale(VisualChange_z, center = TRUE, scale = FALSE),
    SemanticChange_z = scale(SemanticChange_z, center = TRUE, scale = FALSE),
    AudioChange_z    = scale(AudioChange_z, center = TRUE, scale = FALSE),
    PCA_1 = scale(PCA_1, center = TRUE, scale = FALSE),
    PCA_2 = scale(PCA_2, center = TRUE, scale = FALSE),
    PCA_3 = scale(PCA_3, center = TRUE, scale = FALSE),
    PCA_4 = scale(PCA_4, center = TRUE, scale = FALSE),
    PCA_5 = scale(PCA_5, center = TRUE, scale = FALSE)
  )

PC_LIST <- c("PCA_1", "PCA_2", "PCA_3", "PCA_4", "PCA_5")

# ======================================================
# Save output
# ======================================================
sink(OUT_TXT)
cat("KDE timecourse PC × Modality interaction models\n")
cat("=============================================\n\n")

cat("Rows:", nrow(df), "\n")
cat("Participants:", length(unique(df$idno)), "\n")
cat("Videos:", length(unique(df$VideoName)), "\n\n")

# ======================================================
# Loop over PCs
# ======================================================
for (pc in PC_LIST) {

  cat("=============================================\n")
  cat("ANALYSES FOR", pc, "\n")
  cat("=============================================\n\n")

  # ---------------- PC × Visual ----------------
  cat("MODEL:", pc, "× VisualChange\n")
  cat("---------------------------------------------\n")

  f_vis <- as.formula(
    paste0(
      "KDE_density ~ VisualChange_z * ", pc,
      " + SemanticChange_z + AudioChange_z + (1 | idno) + (1 | VideoName)"
    )
  )

  m_vis <- lmer(f_vis, data = df, REML = FALSE)
  print(summary(m_vis))
  print(anova(m_vis))
  cat("\n\n")

  # ---------------- PC × Semantic ----------------
  cat("MODEL:", pc, "× SemanticChange\n")
  cat("---------------------------------------------\n")

  f_sem <- as.formula(
    paste0(
      "KDE_density ~ SemanticChange_z * ", pc,
      " + VisualChange_z + AudioChange_z + (1 | idno) + (1 | VideoName)"
    )
  )

  m_sem <- lmer(f_sem, data = df, REML = FALSE)
  print(summary(m_sem))
  print(anova(m_sem))
  cat("\n\n")

  # ---------------- PC × Audio ----------------
  cat("MODEL:", pc, "× AudioChange\n")
  cat("---------------------------------------------\n")

  f_aud <- as.formula(
    paste0(
      "KDE_density ~ AudioChange_z * ", pc,
      " + VisualChange_z + SemanticChange_z + (1 | idno) + (1 | VideoName)"
    )
  )

  m_aud <- lmer(f_aud, data = df, REML = FALSE)
  print(summary(m_aud))
  print(anova(m_aud))
  cat("\n\n")

  # ---------------- Combined interaction ----------------
  cat("MODEL:", pc, "× All stimulus changes\n")
  cat("---------------------------------------------\n")

  f_all <- as.formula(
    paste0(
      "KDE_density ~ ", pc,
      " * (VisualChange_z + SemanticChange_z + AudioChange_z) + ",
      "(1 | idno) + (1 | VideoName)"
    )
  )

  m_all <- lmer(f_all, data = df, REML = FALSE)
  print(summary(m_all))
  print(anova(m_all))
  cat("\n\n")
}

# ======================================================
# Stop saving output
# ======================================================
sink()

cat("PC × Modality interaction model results saved to:\n", OUT_TXT, "\n")
