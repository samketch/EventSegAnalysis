data <- read.csv("C:\\Users\\Sam\\Downloads\\Elife_data (1)\\Mapping patterns of thought onto brain activity during movie-watching Data and Scripts\\For Data Sharing\\Data files\\Timecourse data\\Gradient_timecourse_bymovie\\master_gradient_timecourse_with_boundarydensity.csv")

head(data)


library(lme4)
library(lmerTest)
library(dplyr)

model<-lmer(BoundaryDensity ~ gradient1 + gradient2 + gradient3 + gradient4 + gradient5 + pc1 + pc2 + pc3 + pc4 +
              gradient1:pc1 + gradient1:pc2 + gradient1:pc3 +
              gradient2:pc1 + gradient2:pc2 + gradient2:pc3 +
              gradient3:pc1 + gradient3:pc2 + gradient3:pc3 +
              gradient4:pc1 + gradient4:pc2 + gradient4:pc3 +
              gradient5:pc1 + gradient5:pc2 + gradient5:pc3 +
              (1|task_name),
            data=data)

summary(model)

model_pc4 <- lmer(pc4 ~ gradient1 + gradient2 + gradient3 + gradient4 + gradient5 +
                        (1|task_name),
                        data=data)
summary(model_pc4)

model_grad3 <- lmer(gradient3 ~ pc1 + pc2 + pc3 + pc4 +
                        (1|task_name),
                      data=data)
summary(model_grad3)