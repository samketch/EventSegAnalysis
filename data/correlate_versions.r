library(dplyr)
library(ggplot2)

data <- read.csv("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\merged_output.csv")

split_half_pc <- function(df, seed = 1) {
  subs <- unique(df$participant)

  set.seed(seed)
  half1 <- sample(subs, floor(length(subs) / 2))
  half2 <- setdiff(subs, half1)

  df$half <- ifelse(df$participant %in% half1, "half1", "half2")

  tc <- df %>%
    group_by(half, Task_name, Run_time) %>%
    summarise(
      PCA_1 = mean(PCA_1, na.rm = TRUE),
      PCA_2 = mean(PCA_2, na.rm = TRUE),
      PCA_3 = mean(PCA_3, na.rm = TRUE),
      PCA_4 = mean(PCA_4, na.rm = TRUE),
      .groups = "drop"
    )

  half1_tc <- tc %>% filter(half == "half1")
  half2_tc <- tc %>% filter(half == "half2")

  merged <- merge(
    half1_tc,
    half2_tc,
    by = c("Task_name", "Run_time"),
    suffixes = c("_h1", "_h2")
  )

  corrs <- c(
    PC1 = cor(merged$PCA_1_h1, merged$PCA_1_h2, use = "complete.obs"),
    PC2 = cor(merged$PCA_2_h1, merged$PCA_2_h2, use = "complete.obs"),
    PC3 = cor(merged$PCA_3_h1, merged$PCA_3_h2, use = "complete.obs"),
    PC4 = cor(merged$PCA_4_h1, merged$PCA_4_h2, use = "complete.obs")
  )

  list(
    corrs = corrs,
    merged = merged
  )
}

data_split <- split_half_pc(data)

data_split$corrs
head(data_split$merged)

split_df <- data.frame(
  PC = names(data_split$corrs),
  Correlation = as.numeric(data_split$corrs)
)

p_bar <- ggplot(split_df, aes(x = PC, y = Correlation, fill = PC)) +
  geom_col(width = 0.7) +
  theme_minimal() +
  labs(
    title = "Split-half reliability",
    x = "Principal Component",
    y = "Correlation"
  ) +
  theme(legend.position = "none")

p_bar

ggsave(
  "C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\split_half_barplot.png",
  p_bar,
  width = 7,
  height = 5,
  dpi = 300
)

split_df <- split_df %>%
  arrange(desc(Correlation))

ggplot(split_df, aes(x = reorder(PC, Correlation), y = Correlation, fill = PC)) +
  geom_col(width = 0.7) +
  coord_flip() +
  theme_minimal() +
  labs(
    title = "Split-half reliability",
    x = "Principal Component",
    y = "Correlation"
  ) +
  theme(legend.position = "none")

plot_pc_comparison <- function(df, xvar, yvar, title_text) {
  ggplot(df, aes(x = .data[[xvar]], y = .data[[yvar]])) +
    geom_point(alpha = 0.7) +
    geom_bar(stat = "identity", alpha = 0.3) +
    facet_wrap(~Task_name, scales = "free") +
    theme_minimal() +
    labs(
      title = title_text,
      x = xvar,
      y = yvar
    )
}

plot_pc_comparison(data_split$merged, "PCA_1_h1", "PCA_1_h2", "PC1 split-half")
plot_pc_comparison(data_split$merged, "PCA_2_h1", "PCA_2_h2", "PC2 split-half")
plot_pc_comparison(data_split$merged, "PCA_3_h1", "PCA_3_h2", "PC3 split-half")
plot_pc_comparison(data_split$merged, "PCA_4_h1", "PCA_4_h2", "PC4 split-half")

ggsave("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\PC1_split_half.png",
       plot_pc_comparison(data_split$merged, "PCA_1_h1", "PCA_1_h2", "PC1 split-half"),
       width = 12, height = 8, dpi = 300)

ggsave("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\PC2_split_half.png",
       plot_pc_comparison(data_split$merged, "PCA_2_h1", "PCA_2_h2", "PC2 split-half"),
       width = 12, height = 8, dpi = 300)

ggsave("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\PC3_split_half.png",
       plot_pc_comparison(data_split$merged, "PCA_3_h1", "PCA_3_h2", "PC3 split-half"),
       width = 12, height = 8, dpi = 300)

ggsave("C:\\Users\\Sam\\Documents\\GitHub\\EventSegAnalysis\\data\\PC4_split_half.png",
       plot_pc_comparison(data_split$merged, "PCA_4_h1", "PCA_4_h2", "PC4 split-half"),
       width = 12, height = 8, dpi = 300)