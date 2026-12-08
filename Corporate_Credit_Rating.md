---
title: "Corporate Credit Rating - Ordered Logit Prototype"
output: html_document
date: "2026-12-08"
---

```{r setup, message=FALSE, warning=FALSE}
library(dplyr)
library(MASS)
```

### 1. Data Loading & Scope

Load the raw corporate credit rating dataset and check the distribution of ratings across agencies.

```{r load-data}
df <- read.csv("~/Downloads/corporate_rating.csv")

unique(df$Rating)
prop.table(table(df$Rating.Agency.Name))
```

Standard & Poor's accounts for the largest share of observations (~36.7%). Filter to S&P ratings only and set `Rating` as an ordered factor from best (`AAA`) to worst (`CCC`).

```{r filter-sp}
tiers <- c("AAA", "AA", "A", "BBB", "BB", "B", "CCC")

df_sp <- df %>%
  filter(Rating.Agency.Name == "Standard & Poor's Ratings Services", Rating %in% tiers) %>%
  mutate(Rating = factor(Rating, levels = tiers, ordered = TRUE))
```

### 2. Outlier Treatment & Univariate Screening

Cap extreme financial ratios at the 1st and 99th percentiles to prevent denominator outliers from distorting model estimates.

```{r winsorize}
winsorize <- function(x, probs = c(0.01, 0.99)) {
  q <- quantile(x, probs = probs, na.rm = TRUE)
  pmax(pmin(x, q[2]), q[1])
}

num_cols <- df_sp %>%
  dplyr::select(where(is.numeric)) %>%
  names()

df_win <- df_sp %>%
  mutate(across(all_of(num_cols), winsorize))
```

Rank all numeric ratios by their Spearman correlation against the ordered rating tiers.

```{r univariate-screen}
rating_num <- as.numeric(df_win$Rating)

uni_screen <- sapply(num_cols, function(col) {
  cor(df_win[[col]], rating_num, method = "spearman", use = "complete.obs")
})

uni_df <- data.frame(
  variable = names(uni_screen),
  spearman_cor = round(uni_screen, 3),
  abs_cor = round(abs(uni_screen), 3)
) %>%
  arrange(desc(abs_cor))

print(uni_df)
```

### 3. Feature Selection & Collinearity Check

Pick top-performing ratios across key financial dimensions (profitability, margins, cash flow, leverage, and operating efficiency), dropping liquidity ratios (`currentRatio`, `quickRatio`) due to counterintuitive positive signs. Check pairwise Spearman correlations to remove redundant metrics.

```{r collinearity-check}
candidates <- c(
  "returnOnCapitalEmployed",   # capital efficiency
  "returnOnAssets",            # asset return (check collinearity with ROCE)
  "ebitPerRevenue",            # operating margin
  "operatingCashFlowPerShare", # cash flow generation
  "debtRatio",                 # leverage
  "assetTurnover"              # operating efficiency
)

cor_mat <- cor(df_win[, candidates], method = "spearman", use = "complete.obs")
round(cor_mat, 2)
```

### 4. Ordered Logit Model & Stepwise Selection

Drop `returnOnAssets` (`r=0.89` with `returnOnCapitalEmployed`), standardize predictors, split 70/30 into train and test sets, and run bidirectional stepwise selection.

```{r fit-model}
set.seed(42)

selected_vars <- c(
  "returnOnCapitalEmployed",
  "ebitPerRevenue",
  "operatingCashFlowPerShare",
  "debtRatio",
  "assetTurnover"
)

df_model <- df_win %>%
  dplyr::select(Rating, all_of(selected_vars)) %>%
  na.omit() %>%
  mutate(across(all_of(selected_vars), ~ as.numeric(scale(.))))

train_idx <- sample(seq_len(nrow(df_model)), size = floor(0.7 * nrow(df_model)))
train_df  <- df_model[train_idx, ]
test_df   <- df_model[-train_idx, ]

fit_full <- polr(Rating ~ ., data = train_df, Hess = TRUE)
fit_step <- stepAIC(fit_full, direction = "both", trace = FALSE)

summary(fit_step)
```

### 5. Out-of-Sample Accuracy & Validation

Evaluate test-set prediction accuracy (exact match and within ±1 notch) alongside the confusion matrix.

```{r notch-accuracy}
pred_rating <- predict(fit_step, newdata = test_df, type = "class")

actual_num <- as.numeric(test_df$Rating)
pred_num   <- as.numeric(pred_rating)
diff_notch <- abs(actual_num - pred_num)

exact_match <- mean(diff_notch == 0)
within_1    <- mean(diff_notch <= 1)

cat("Exact Match Accuracy:", round(exact_match * 100, 1), "%\n")
cat("±1 Notch Accuracy:   ", round(within_1 * 100, 1), "%\n\n")

table(Actual = test_df$Rating, Predicted = pred_rating)
```

Run rank-order discrimination tests (Harrell's C-index, Somers' D, Spearman correlation), binary ROC-AUC and KS at the Investment Grade / High Yield cutoff (`BBB` vs. `BB`), and compare actual vs. predicted rating distributions.

```{r discrimination-calibration}
# Continuous latent risk score (higher score = worse credit quality)
latent_score <- as.numeric(as.matrix(test_df[, names(coef(fit_step))]) %*% coef(fit_step))
actual_num   <- as.numeric(test_df$Rating)

# Pairwise concordance for ordinal C-index and Somers' D
pairs       <- expand.grid(i = seq_along(actual_num), j = seq_along(actual_num))
valid_pairs <- pairs[actual_num[pairs$i] > actual_num[pairs$j], ]

concordant <- sum(latent_score[valid_pairs$i] > latent_score[valid_pairs$j])
ties       <- sum(latent_score[valid_pairs$i] == latent_score[valid_pairs$j])
c_index    <- (concordant + 0.5 * ties) / nrow(valid_pairs)
somers_d   <- 2 * c_index - 1

spearman_rho <- cor(latent_score, actual_num, method = "spearman")

# Binary AUC and KS at the IG (BBB & above) vs. HY (BB & below) threshold
y_hy <- ifelse(actual_num >= 5, 1, 0)
p_hy <- rowSums(predict(fit_step, newdata = test_df, type = "probs")[, c("BB", "B", "CCC")])

r_hy   <- rank(p_hy)
n1     <- sum(y_hy == 1)
n0     <- sum(y_hy == 0)
auc_hy <- (sum(r_hy[y_hy == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)

ord     <- order(p_hy)
cum_bad <- cumsum(y_hy[ord]) / n1
cum_gd  <- cumsum(1 - y_hy[ord]) / n0
ks_hy   <- max(abs(cum_bad - cum_gd))

cat("=== Discrimination Metrics (Test Set) ===\n")
cat("Ordinal C-index:         ", round(c_index, 3), "\n")
cat("Somers' D:               ", round(somers_d, 3), "\n")
cat("Spearman Rank Corr:      ", round(spearman_rho, 3), "\n")
cat("IG / HY Boundary AUC:    ", round(auc_hy, 3), "\n")
cat("IG / HY Boundary KS:     ", round(ks_hy, 3), "\n\n")

# Actual vs. predicted rating distribution (%)
dist_compare <- data.frame(
  Rating        = tiers,
  Actual_Pct    = round(as.numeric(prop.table(table(test_df$Rating))) * 100, 1),
  Predicted_Pct = round(as.numeric(prop.table(table(pred_rating))) * 100, 1)
)
print(dist_compare)
```