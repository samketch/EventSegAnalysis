mdes_kde_data <- read.csv("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\Interpolated_PCA_KDE_timecourse.csv")

gradient_data <- read.csv("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\8_movies_fmri\\Gradient_timecourse_bymovie\\final_assignment_data\\gradient_coords.csv")

library(tidyverse)

merged_data <- mdes_kde_data %>%
  left_join(
    gradient_data %>%
      select(VideoName, Run_time, gradient_1, gradient_2, gradient_3, gradient_4, gradient_5),
    by = c("VideoName", "Run_time")
  )

write.csv(
  merged_data,
  "C:/Users/Sam/Documents/GitHub/EventSegAnalysis/data/Master_Gradient_interp_PCA_KDE_timecourse.csv",
  row.names = FALSE
)
