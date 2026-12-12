#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript r_analytics/superweek_cross_validation.R <input_mc_csv> <output_summary_txt>")
}

input_csv <- args[1]
output_txt <- args[2]

path_df <- read.csv(input_csv)

t_res <- t.test(path_df$roadmap_outperf_pctp, mu = 0)
mean_outperf <- mean(path_df$roadmap_outperf_pctp)
t_stat <- as.numeric(t_res$statistic)
p_val <- t_res$p.value

ols_model <- lm(
  roadmap_outperf_pctp ~ cpi_ppi_shock + ai_credit_stress +
    boj_carry_unwind + quad_witching_vol,
  data = path_df
)

header_line <- "=== R Cross-Validation: Dec 2026 W3 Superweek (CPI/Nscale/BOJ/Quadruple Witching) ==="
stats_line <- sprintf(
  "Paths: %d | Mean Roadmap Outperformance: %+.4f%%p | t-stat: %.4f | p-value: %.3e",
  nrow(path_df),
  mean_outperf,
  t_stat,
  p_val
)

summary_lines <- c(
  header_line,
  stats_line,
  "",
  capture.output(summary(ols_model))
)

writeLines(summary_lines, con = output_txt)
cat(sprintf("[R-CV DONE] Saved exact R summary to %s\n", output_txt))
