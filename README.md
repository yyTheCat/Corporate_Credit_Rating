# Corporate Credit Rating — Ordered Logit Prototype

A shadow rating prototype in R modeling Standard & Poor's corporate credit ratings (`AAA` to `CCC`) from financial ratios using proportional-odds ordered logistic regression (`MASS::polr`).

## Methodology

1. **Data Scope & Outlier Treatment**
   * Filtered the public Kaggle *Corporate Credit Rating* dataset (`corporate_rating.csv`) to Standard & Poor's Ratings Services observations across seven rating tiers (`AAA`, `AA`, `A`, `BBB`, `BB`, `B`, `CCC`).
   * Applied 1% / 99% winsorization across all numeric ratios to prevent denominator outliers from skewing parameter estimates.

2. **Feature Selection & Collinearity Screening**
   * Ranked numeric indicators by univariate Spearman rank correlation against ordered rating tiers.
   * Grouped candidate ratios across core credit dimensions (profitability, operating margin, cash flow, leverage, and asset efficiency) while dropping liquidity ratios (`currentRatio`, `quickRatio`) due to counterintuitive positive signs.
   * Screened pairwise Spearman correlations (`|r| > 0.70`) to eliminate redundant ratios (e.g., dropping `returnOnAssets` in favor of `returnOnCapitalEmployed`) and standardized predictors (`Z-score`).

3. **Model Estimation**
   * Split the cleaned sample 70/30 into training and test sets (`set.seed(42)`).
   * Fitted an ordered logit model with bidirectional stepwise selection (`stepAIC`), retaining two statistically significant predictors with economically consistent signs:
     * `returnOnCapitalEmployed` ($\beta = -0.905$, higher return improves credit quality)
     * `debtRatio` ($\beta = +0.447$, higher leverage increases credit risk)

4. **Validation & Calibration Checks**
   * Evaluated out-of-sample tier accuracy (exact match and within $\pm 1$ notch).
   * Assessed rank-order discrimination via Harrell's C-index, Somers' D, and Spearman rank correlation, alongside binary ROC-AUC and KS at the Investment Grade (`BBB` and above) vs. High Yield (`BB` and below) threshold.
   * Compared actual vs. predicted rating distributions to check tail calibration.

## Out-of-Sample Results (Test Set)

| Validation Metric | Result |
| :--- | :--- |
| **Exact Match Accuracy** | 40.4% |
| **$\pm 1$ Notch Accuracy** | 90.1% |
| **Ordinal C-index** | 0.699 |
| **Somers' D** | 0.398 |
| **Spearman Rank Correlation** | 0.443 |
| **IG / HY Boundary ROC-AUC** | 0.693 |
| **IG / HY Boundary KS** | 0.324 |

## Key Takeaways

* **Strong $\pm 1$ Notch Baseline:** A parsimonious two-factor quantitative model captures ~90% of test-set ratings within one notch and achieves a ~0.70 ordinal C-index.
* **Tail Compression:** Predicted ratings cluster heavily in the middle `BBB` (29.6%) and `BB` (63.2%) tiers while under-predicting outer tiers (`A` and `B`). In institutional credit scorecards, incorporating entity size (e.g., total assets or revenue) and qualitative overlays is essential for separating tail credits.

## Repository Contents

* `Corporate_Credit_Rating.Rmd` — R Markdown script covering data cleaning, variable screening, model fitting, and discrimination/calibration diagnostics.
* `Corporate_Credit_Rating.html` — Knitted HTML report with full console outputs and tables *(if uploaded)*.
* *Note: The raw dataset (`corporate_rating.csv`) is omitted from this repository and can be downloaded from Kaggle.*
