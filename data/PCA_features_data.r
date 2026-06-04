library(tidyverse)

# load mDES data
mdes_data <- read.csv("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\output.csv")

mdes_data <- mdes_data %>%
  select(idno, Task_name, Run_time, PCA_1, PCA_2, PCA_3, PCA_4, PCA_5) %>%
  mutate(
    Task_name = recode(Task_name,
      "pulp_fiction_6m.mp4"       = "pulpFiction",
      "the_prestige_6m.mp4"       = "prestige",
      "shawshank clip_6m.mp4"     = "shawshank",
      "12 years_6m.mp4"           = "12_years",
      "back to the future_6m.mp4" = "backToFuture",
      "Movie Task-lms"            = "lms",
      "Movie Task-c4"             = "c4",
      "Movie Task-summer"         = "500Days"
    ),
    Run_time = as.numeric(Run_time)
  )

  mdes_data <- mdes_data %>%
  group_by(Task_name, Run_time) %>%
  summarise(
    PCA_1 = mean(PCA_1, na.rm = TRUE),
    PCA_2 = mean(PCA_2, na.rm = TRUE),
    PCA_3 = mean(PCA_3, na.rm = TRUE),
    PCA_4 = mean(PCA_4, na.rm = TRUE),
    PCA_5 = mean(PCA_5, na.rm = TRUE),
    .groups = "drop"
  )
  head(mdes_data)

# ---------------------------
# semantic change
# ---------------------------
semantic_dir <- "C:\\Users\\Sam\\Documents\\GitHub\\Feature-Analysis\\semantic\\new_outputs"

semantic_files <- list.files(
  semantic_dir,
  pattern = "_aligned_semantic_regressor\\.csv$",
  full.names = TRUE
)

semantic_data <- map_dfr(semantic_files, function(f) {
  task_name <- basename(f) %>%
    str_remove("_aligned_semantic_regressor\\.csv$")
  
  read.csv(f) %>%
    mutate(Task_name = task_name)
})

semantic_data <- semantic_data %>%
  mutate(
    Run_time = as.numeric(time),
    semantic_change = cosine_diff_prev
  ) %>%
  select(Task_name, Run_time, semantic_change)

# ---------------------------
# audio change
# ---------------------------
audio_dir <- "C:\\Users\\Sam\\Documents\\GitHub\\Feature-Analysis\\audio\\outputs"

audio_files <- list.files(
  audio_dir,
  pattern = "_wavlm_large_audiochange_1hz\\.csv$",
  full.names = TRUE
)

audio_data <- map_dfr(audio_files, function(f) {
  task_name <- basename(f) %>%
    str_remove("_wavlm_large_audiochange_1hz\\.csv$")
  
  read.csv(f) %>%
    mutate(Task_name = task_name)
})


# adjust these column names if needed
audio_data <- audio_data %>%
  mutate(
    Run_time = as.numeric(time_s),
    audio_change = audioChange
  ) %>%
  select(Task_name, Run_time, audio_change)

# ---------------------------
# visual change
# ---------------------------
visual_dir <- "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\Embeddings\\Visual_Embeddings\\Frame_Embeddings\\3d_model\\outputs"

visual_files <- list.files(
  visual_dir,
  pattern = "_visualchange\\.csv$",
  full.names = TRUE
)

visual_data <- map_dfr(visual_files, function(f) {
  task_name <- basename(f) %>%
    str_remove("_visualchange\\.csv$")
  
  read.csv(f) %>%
    mutate(Task_name = task_name)
})

boundary_data <- read.csv("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\all_videos_kde_timeseries.csv")
boundary_data$Task_name <- boundary_data$VideoName
boundary_data <- boundary_data %>%
  mutate(
    Task_name = recode(Task_name,
      "pulp_fiction_6m.mp4"       = "pulpFiction",
      "the_prestige_6m.mp4"       = "prestige",
      "shawshank clip_6m.mp4"     = "shawshank",
      "12 years_6m.mp4"           = "12_years",
      "back to the future_6m.mp4" = "backToFuture",
      "Movie Task-lms"            = "lms",
      "Movie Task-c4"             = "c4",
      "Movie Task-summer"         = "500Days"
    ),
    Run_time = as.numeric(Run_time)
  )

head(boundary_data)
# adjust these column names if needed
visual_data <- visual_data %>%
  mutate(
    Run_time = as.numeric(Time.s.),
    visual_change = VisualChange
  ) %>%
  select(Task_name, Run_time, visual_change)

# ---------------------------
# merge all together
# ---------------------------
mdes_features <- mdes_data %>%
  left_join(semantic_data, by = c("Task_name", "Run_time")) %>%
  left_join(audio_data, by = c("Task_name", "Run_time")) %>%
  left_join(visual_data, by = c("Task_name", "Run_time")) %>%
  left_join(boundary_data %>% select(Task_name, Run_time, BoundaryDensity), by = c("Task_name", "Run_time"))

head(mdes_features)

mdes_features$ID <- mdes_features$PCA_1
mdes_features$SE <- mdes_features$PCA_2
mdes_features$EK <- mdes_features$PCA_3
mdes_features$DD <- mdes_features$PCA_4
mdes_features$PE <- mdes_features$PCA_5

# mlm 

library(lme4)
library(lmerTest)

model <- lmer(BoundaryDensity ~ (ID + SE + EK + DD + PE) * (semantic_change + audio_change + visual_change) + (1 | Task_name), data = mdes_features)
summary(model)

library(interactions)
interact_plot(model, pred = SE, modx = semantic_change, plot.points = FALSE)
