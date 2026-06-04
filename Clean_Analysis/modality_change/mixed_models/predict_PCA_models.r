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

OUT_TXT <- "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\Clean_Analysis\\modality_change\\mixed_models\\PCA_predicted_by_modality_simple_LMM.txt"

# ======================================================
# Load data
# ======================================================
df <- read.csv(DATA_PATH)

# ======================================================
# Setup
# ======================================================
df$idno <- factor(df$idno)
df$VideoName <- factor(df$VideoName)

# Mean-center predictors for interpretability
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

# ======================================================
# Save output
# ======================================================
sink(OUT_TXT)

cat("PCA predicted by stimulus modality change\n")
cat("========================================\n\n")

cat("Rows:", nrow(df), "\n")
cat("Participants:", length(unique(df$idno)), "\n")
cat("Videos:", length(unique(df$VideoName)), "\n\n")

# ======================================================
# Function to run and print models
# ======================================================
run_model <- function(pca_var) {

  cat("=============================================\n")
  cat("OUTCOME:", pca_var, "\n")
  cat("=============================================\n\n")

  formula_str <- paste0(
    pca_var,
    " ~ VisualChange_z + SemanticChange_z + AudioChange_z + ",
    "(1 | idno) + (1 | VideoName)"
  )

  model <- lmer(
    as.formula(formula_str),
    data = df,
    REML = FALSE
  )

  print(summary(model))
  cat("\n")
  print(anova(model))
  cat("\n\n")
}

# ======================================================
# Run models for all PCA components
# ======================================================
run_model("PCA_1")
run_model("PCA_2")
run_model("PCA_3")
run_model("PCA_4")
run_model("PCA_5")

# ======================================================
# Stop saving output
# ======================================================
sink()

cat("Results saved to:\n", OUT_TXT, "\n")
