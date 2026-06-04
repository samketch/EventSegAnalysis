# Load packages
library(lme4)
library(lmerTest)
library(dplyr)
library(readr)

# Path to your interpolated dataset
data_path <- "C:\\Users\\Sam\\Downloads\\Elife_data\\Mapping patterns of thought onto brain activity during movie-watching Data and Scripts\\For Data Sharing\\Data files\\PCA data\\COGWATCH_pca_n120.csv"

# Load data
df <- read_csv(data_path)

# Replace missing KDE values with zero
df$KDE_density[is.na(df$KDE_density)] <- 0

# Drop any remaining missing values
#df <- df %>% drop_na()

# Z score gradients within each video
grad_cols <- paste0("gradient_", 1:5)

df <- df %>%
  group_by(VideoName) %>%
  mutate(across(all_of(grad_cols), ~ as.numeric(scale(.x)), .names = "{.col}")) %>%
  ungroup()

# Z score KDE within each video
df <- df %>%
  group_by(VideoName) %>%
  mutate(KDE_density = as.numeric(scale(KDE_density))) %>%
  ungroup()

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


model <- lmer(PCA_2 ~ gradient_3 + (1 | idno) + (1 | VideoName), data = df)
summary(model)
# Fit crossed random effects model
model <- lmer(
  KDE_density ~ 
    gradient_1 + gradient_2 + gradient_3 + gradient_4 + gradient_5 + PCA_4 +
    gradient_1:PCA_1 + gradient_1:PCA_2 + gradient_1:PCA_3 +
    gradient_2:PCA_1 + gradient_2:PCA_2 + gradient_2:PCA_3 +
    gradient_3:PCA_1 + gradient_3:PCA_2 + gradient_3:PCA_3 +
    gradient_4:PCA_1 + gradient_4:PCA_2 + gradient_4:PCA_3 +
    gradient_5:PCA_1 + gradient_5:PCA_2 + gradient_5:PCA_3 +
    (1 | idno) +
    (1 | VideoName) +
    (1 | ProbeWindow),
  data = df
)

# Show model summary
summary(model)

setwd("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\Clean_Analysis\\Gradient_BoundaryLMM")
library(broom.mixed)
library(dplyr)
library(readr)

# Convert all fixed effects to a tidy table
all_results <- broom.mixed::tidy(model, effects = "fixed")

# Save full fixed effect results
write_csv(all_results, "all_LMM_results.csv")

# Define the terms you want to extract
terms_to_keep <- c(
  "gradient_3",
  "gradient_5",
  "gradient_3:PCA_1",
  "gradient_5:PCA_2",
  "gradient_5:PCA_3",
  "gradient_1:PCA_2"
)

# Filter the table
selected_results <- all_results %>%
  filter(term %in% terms_to_keep)

# Save subset
write_csv(selected_results, "selected_LMM_results.csv")


# Load packages
library(lme4)
library(lmerTest)
library(dplyr)
library(readr)

# Path to your interpolated dataset
data_path <- "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\Interpolated_Gradient_PCA_KDE_timecourse.csv"

# Load data
df <- read_csv(data_path)

# Replace missing KDE values with zero
df$KDE_density[is.na(df$KDE_density)] <- 0

# Drop any remaining missing values
#df <- df %>% drop_na()

# Z score gradients within each video
grad_cols <- paste0("gradient_", 1:5)

df <- df %>%
  group_by(VideoName) %>%
  mutate(across(all_of(grad_cols), ~ as.numeric(scale(.x)), .names = "{.col}")) %>%
  ungroup()

# Z score KDE within each video
df <- df %>%
  group_by(VideoName) %>%
  mutate(KDE_density = as.numeric(scale(KDE_density))) %>%
  ungroup()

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


# Fit crossed random effects model
model <- lmer(
  KDE_density ~ 
    BoundaryClass +
    gradient_1 + gradient_2 + gradient_3 + gradient_4 + gradient_5 +
    gradient_1:PCA_1 + gradient_1:PCA_2 + gradient_1:PCA_3 +
    gradient_2:PCA_1 + gradient_2:PCA_2 + gradient_2:PCA_3 +
    gradient_3:PCA_1 + gradient_3:PCA_2 + gradient_3:PCA_3 +
    gradient_4:PCA_1 + gradient_4:PCA_2 + gradient_4:PCA_3 +
    gradient_5:PCA_1 + gradient_5:PCA_2 + gradient_5:PCA_3 +
    BoundaryClass:PCA_1 +
    BoundaryClass:PCA_2 +
    BoundaryClass:PCA_3 +
    (1 | idno) +
    (1 | VideoName),
  data = df
)
# Show model summary
summary(model)

model_gradients<-lmer(KDE_density ~ gradient_1 + gradient_2 + gradient_3 + gradient_4 + gradient_5 +
                         (1 | idno) +
                         (1 | VideoName),
                       data = df
)

summary(model_gradients)

model_gradients_pca<-lmer(KDE_density ~ gradient_1 + gradient_2 + gradient_3 + gradient_4 + gradient_5 +
                         PCA_1 + PCA_2 + PCA_3 +
                         (1 | idno) +
                         (1 | VideoName),
                       data = df
)

summary(model_gradients_pca)


model_gradients_PCA_interactions<-lmer(KDE_density ~ gradient_1 + gradient_2 + gradient_3 + gradient_4 + gradient_5 +
                         PCA_1 + PCA_2 + PCA_3 + PCA_4 + PCA_5 +
                         gradient_1:PCA_1 + gradient_1:PCA_2 + gradient_1:PCA_3 + gradient_1:PCA_4 + gradient_1:PCA_5 +
                         gradient_2:PCA_1 + gradient_2:PCA_2 + gradient_2:PCA_3 + gradient_2:PCA_4 + gradient_2:PCA_5 +
                         gradient_3:PCA_1 + gradient_3:PCA_2 + gradient_3:PCA_3 + gradient_3:PCA_4 + gradient_3:PCA_5 +
                         gradient_4:PCA_1 + gradient_4:PCA_2 + gradient_4:PCA_3 + gradient_4:PCA_4 + gradient_4:PCA_5 +
                         gradient_5:PCA_1 + gradient_5:PCA_2 + gradient_5:PCA_3 + gradient_5:PCA_4 + gradient_5:PCA_5 +
                         (1 | idno),
                       data = df
)

summary(model_gradients_PCA_interactions)


library(lme4)
library(lmerTest)  # gives p-values for fixed effects

model_main <- lmer(
  KDE_density ~
    (gradient_1 + gradient_2 + gradient_3 + gradient_4 + gradient_5) *
    (PCA_1 + PCA_2 + PCA_3 + PCA_4 + PCA_5) +
    (1 | idno) + (1 | VideoName),
  data = df,
  REML = FALSE
)

summary(model_main)
anova(model_main, type = 3)


library(lme4)
library(lmerTest)

# Low gradient_3 (-1 SD)
df$g3_low <- df$gradient_3 + 1
model_low <- lmer(
  KDE_density ~ gradient_3 + PCA_1 + gradient_3:PCA_1 +
    (1 | idno) + (1 | VideoName),
  data = df
)
summary(model_low)$coefficients["PCA_1", ]

# Mean gradient_3 (0)
summary(model_main)$coefficients["PCA_1", ]

# High gradient_3 (+1 SD)
df$g3_high <- df$gradient_3 - 1
model_high <- lmer(
  KDE_density ~ gradient_3 + PCA_1 + gradient_3:PCA_1 +
    (1 | idno) + (1 | VideoName),
  data = df
)
summary(model_high)$coefficients["PCA_1", ]

library(emmeans)

emm <- emtrends(
  model_main,
  ~ gradient_3,
  var = "PCA_1",
  at = list(gradient_3 = c(-1, 0, 1))
)

summary(emm)


library(interactions)

sim_slopes(model = model_main, pred = "PCA_1", modx = "gradient_3", johnson_neyman = TRUE)

summary(df$gradient_3)
quantile(df$gradient_3, probs = c(.90, .95, .99))


interact_plot(model_main, pred = "PCA_1", modx = "gradient_3", plot.points = FALSE)

