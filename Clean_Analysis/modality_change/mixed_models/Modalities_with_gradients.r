# ======================================================
# Libraries
# ======================================================
library(lme4)
library(lmerTest)
library(tidyverse)
library(car)

# ======================================================
# Paths
# ======================================================
DATA_PATH <- "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\master_with_modality_change.csv"

OUT_TXT <- "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\Clean_Analysis\\modality_change\\mixed_models\\gradient_modality_models.txt"

# ======================================================
# Load data
# ======================================================
df <- read.csv(DATA_PATH)

# ======================================================
# Setup
# ======================================================
df$idno <- factor(df$idno)
df$VideoName <- factor(df$VideoName)

# Mean-center predictors, gradients, and PCAs
df <- df %>%
  mutate(
    VisualChange_z   = scale(VisualChange_z, center = TRUE, scale = FALSE),
    SemanticChange_z = scale(SemanticChange_z, center = TRUE, scale = FALSE),
    AudioChange_z    = scale(AudioChange_z, center = TRUE, scale = FALSE),

    gradient_1 = scale(gradient_1, center = TRUE, scale = FALSE),
    gradient_2 = scale(gradient_2, center = TRUE, scale = FALSE),
    gradient_3 = scale(gradient_3, center = TRUE, scale = FALSE),
    gradient_4 = scale(gradient_4, center = TRUE, scale = FALSE),
    gradient_5 = scale(gradient_5, center = TRUE, scale = FALSE),

    PCA_1 = scale(PCA_1, center = TRUE, scale = FALSE),
    PCA_2 = scale(PCA_2, center = TRUE, scale = FALSE),
    PCA_3 = scale(PCA_3, center = TRUE, scale = FALSE),
    PCA_4 = scale(PCA_4, center = TRUE, scale = FALSE),
    PCA_5 = scale(PCA_5, center = TRUE, scale = FALSE)
  )

GRAD_LIST <- paste0("gradient_", 1:5)
PCA_LIST  <- paste0("PCA_", 1:5)
MOD_LIST  <- c("VisualChange_z", "SemanticChange_z", "AudioChange_z")

# ======================================================
# Save output
# ======================================================
sink(OUT_TXT)

cat("Raw gradient score × sensory modality analyses\n")
cat("=============================================\n\n")

cat("Rows:", nrow(df), "\n")
cat("Participants:", length(unique(df$idno)), "\n")
cat("Videos:", length(unique(df$VideoName)), "\n\n")

# ======================================================
# Gradient × modality models
# ======================================================
for (grad in GRAD_LIST) {

  cat("=============================================\n")
  cat("ANALYSES FOR", grad, "\n")
  cat("=============================================\n\n")

  # Gradient predicted by modality
  cat("MODEL: Modality change predicting", grad, "\n")
  cat("---------------------------------------------\n")

  f_grad <- as.formula(
    paste0(
      grad,
      " ~ VisualChange_z + SemanticChange_z + AudioChange_z + ",
      "(1 | idno) + (1 | VideoName)"
    )
  )

  m_grad <- lmer(f_grad, data = df, REML = FALSE)
  print(summary(m_grad))
  print(anova(m_grad))
  cat("\n\n")

  # Gradient × Visual
  f_vis <- as.formula(
    paste0(
      "KDE_density ~ VisualChange_z * ", grad,
      " + SemanticChange_z + AudioChange_z + ",
      "(1 | idno) + (1 | VideoName)"
    )
  )

  cat("MODEL:", grad, "× VisualChange predicting KDE\n")
  cat("---------------------------------------------\n")
  m_vis <- lmer(f_vis, data = df, REML = FALSE)
  print(summary(m_vis))
  print(anova(m_vis))
  cat("\n\n")

  # Gradient × Semantic
  f_sem <- as.formula(
    paste0(
      "KDE_density ~ SemanticChange_z * ", grad,
      " + VisualChange_z + AudioChange_z + ",
      "(1 | idno) + (1 | VideoName)"
    )
  )

  cat("MODEL:", grad, "× SemanticChange predicting KDE\n")
  cat("---------------------------------------------\n")
  m_sem <- lmer(f_sem, data = df, REML = FALSE)
  print(summary(m_sem))
  print(anova(m_sem))
  cat("\n\n")

  # Gradient × Audio
  f_aud <- as.formula(
    paste0(
      "KDE_density ~ AudioChange_z * ", grad,
      " + VisualChange_z + SemanticChange_z + ",
      "(1 | idno) + (1 | VideoName)"
    )
  )

  cat("MODEL:", grad, "× AudioChange predicting KDE\n")
  cat("---------------------------------------------\n")
  m_aud <- lmer(f_aud, data = df, REML = FALSE)
  print(summary(m_aud))
  print(anova(m_aud))
  cat("\n\n")

  # Gradient × all modalities
  f_all <- as.formula(
    paste0(
      "KDE_density ~ ", grad,
      " * (VisualChange_z + SemanticChange_z + AudioChange_z) + ",
      "(1 | idno) + (1 | VideoName)"
    )
  )

  cat("MODEL:", grad, "× all modality changes predicting KDE\n")
  cat("---------------------------------------------\n")
  m_all <- lmer(f_all, data = df, REML = FALSE)
  print(summary(m_all))
  print(anova(m_all))
  cat("\n\n")
}



# ======================================================
# PCA + all gradients × modality models
# One model per PCA
# ======================================================

OUT_TXT_PCA_GRAD <- "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\Clean_Analysis\\modality_change\\mixed_models\\PCA_Gradient_Modality_models.txt"

PCA_LIST <- paste0("PCA_", 1:5)

# ======================================================
# Save output
# ======================================================
sink(OUT_TXT_PCA_GRAD)

cat("PCA + ALL GRADIENTS × MODALITY MODELS\n")
cat("=============================================\n\n")

cat("Rows:", nrow(df), "\n")
cat("Participants:", length(unique(df$idno)), "\n")
cat("Videos:", length(unique(df$VideoName)), "\n\n")

# ======================================================
# Loop over PCA components
# ======================================================
for (pca in PCA_LIST) {

  cat("=============================================\n")
  cat("MODEL FOR", pca, "\n")
  cat("=============================================\n\n")

  formula_str <- paste0(
    "KDE_density ~ ",
    pca, " * (VisualChange_z + SemanticChange_z + AudioChange_z) + ",
    "(gradient_1 + gradient_2 + gradient_3 + gradient_4 + gradient_5) * ",
    "(VisualChange_z + SemanticChange_z + AudioChange_z) + ",
    "(1 | idno) + (1 | VideoName)"
  )

  model <- lmer(
    as.formula(formula_str),
    data = df,
    REML = FALSE,
    control = lmerControl(
      optimizer = "nloptwrap",
      calc.derivs = FALSE
    )
  )

  print(summary(model))
  cat("\n")
  print(Anova(model, type = 3))
  cat("\n\n")
}

# ======================================================
# Stop saving output
# ======================================================
sink()

cat("PCA × Gradient × Modality model results saved to:\n", OUT_TXT_PCA_GRAD, "\n")


