# HomeVista Properties — House Price Prediction

An end-to-end **Supervised Machine Learning (Regression)** pipeline built in Python to predict residential property sale prices (`SalePrice`) using Ordinary Least Squares (OLS) Linear Regression.

---

## 1. Problem Formulation & Dataset Architecture
- **Machine Learning Paradigm:** Supervised Learning — Regression (predicting a continuous numerical target variable, `SalePrice`, from labeled historical property records).
- **Dataset Structure (`2,919` rows × `13` columns):**
  - **Labeled Subset (`1,460` rows, `Id` 0–1459):** Contains ground-truth `SalePrice` values used for Exploratory Data Analysis (EDA), model training, and holdout validation.
  - **Unlabeled Inference Subset (`1,459` rows, `Id` 1460–2918):** Contains blank `SalePrice` values reserved for out-of-sample batch prediction (`HomeVista_Predictions.csv`).
- **Feature Taxonomy:**
  - **Continuous Numerical Features (`6`):** `LotArea`, `OverallCond`, `YearBuilt`, `YearRemodAdd`, `BsmtFinSF2`, `TotalBsmtSF`.
  - **Nominal Categorical Features (`5`):** `MSSubClass` (stored as integer codes representing dwelling types, converted to categorical strings), `MSZoning`, `LotConfig`, `BldgType`, and `Exterior1st`.
  - **Identifier (`1`):** `Id` (dropped prior to training to prevent spurious memorization).

---

## 2. Core Machine Learning Concepts Applied

### A. Exploratory Data Analysis (EDA) & Statistical Insights
- **Target Skewness Analysis:** Histogram and Kernel Density Estimation (KDE) revealed a **right-skewed distribution** in `SalePrice`—most properties cluster between `$120,000` and `$220,000`, while a long right tail of luxury homes extends past `$700,000`.
- **Pearson Correlation & Multicollinearity:** Correlation matrix analysis identified `TotalBsmtSF` (\(r = 0.61\)), `YearBuilt` (\(r = 0.52\)), and `YearRemodAdd` (\(r = 0.51\)) as the strongest positive linear drivers of price, while highlighting moderate collinearity (\(r = 0.59\)) between original construction year and remodel year.

### B. Data Preprocessing & Feature Engineering
- **Missing Value Imputation:**
  - *Numerical Features (`BsmtFinSF2`, `TotalBsmtSF`):* Imputed using the **median** rather than the mean to remain robust against extreme square-footage outliers.
  - *Categorical Features (`MSZoning`, `Exterior1st`):* Imputed using the **mode** (most frequent category) to preserve dominant class distributions.
- **One-Hot Encoding & Avoiding the Dummy Variable Trap:**
  - Categorical variables were transformed into binary indicator vectors (`0`/`1`), expanding the feature space from `11` raw predictors to **`47` numerical features**.
  - Set `drop_first=True` to drop one reference category per feature, preventing **perfect multicollinearity** (where one dummy column can be linearly predicted from the remaining dummies, which destabilizes matrix inversion in Linear Regression).

### C. Train-Test Split & Data Leakage Prevention
- **Holdout Validation (`80/20` Split):** The `1,460` labeled records were partitioned into **`1,168` training samples** and **`292` unseen test samples** (`random_state=42` for reproducibility) to evaluate generalization on out-of-sample data.
- **Z-Score Standardization (`StandardScaler`) without Data Leakage:**
  - Numerical features were standardized using \(z = \frac{x - \mu}{\sigma}\) so high-magnitude features (such as `LotArea` in thousands of sq. ft.) do not disproportionately dominate smaller-scale features (such as `OverallCond` on a 1–10 scale).
  - `fit_transform()` was executed **strictly on `X_train`**, and the learned training parameters (\(\mu_{\text{train}}, \sigma_{\text{train}}\)) were applied via `transform()` to `X_test` and `X_unlabeled`—preventing **data leakage** from test set distributions into model training.

### D. Model Training: Ordinary Least Squares (OLS) Linear Regression
- Fits a linear hyperplane \(\hat{y} = \beta_0 + \sum_{j=1}^{47} \beta_j x_j\) by minimizing the **Residual Sum of Squares (RSS)**:

\[\text{RSS} = \sum_{i=1}^{n} (y_i - \hat{y}_i)^2\]

---

## 3. Model Evaluation & Error Analysis

| Metric | Formula / Meaning | Test Set Result |
| :--- | :--- | :---: |
| **R² Score (Coefficient of Determination)** | Proportion of variance in `SalePrice` explained by the model (\(1 - SS_{\text{res}} / SS_{\text{tot}}\)) | **`0.6648`** |
| **Mean Absolute Error (MAE)** | Average absolute dollar error per property (\(\frac{1}{n}\sum \Vert{}y_i - \hat{y}_i\Vert{}\)) | **`$32,038.26`** |
| **Root Mean Squared Error (RMSE)** | Square root of average squared errors (\(\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}\)), penalizing large outliers | **`$50,708.52`** |

### Key Diagnostic Takeaways
- **Core Market Accuracy:** Actual vs. Predicted scatter plots confirm tight alignment along the ideal \(y = \hat{y}\) diagonal for mid-market homes (`$100,000 – $300,000`).
- **Tail Under-Prediction (`>$400,000`):** RMSE (`$50.7k`) is noticeably higher than MAE (`$32.0k`) because high-value luxury properties are systematically under-predicted—driven by right-skewness in `SalePrice` and the absence of upper-floor living area (`GrLivArea`) or neighborhood quality ratings in the feature set.
- **Future Improvements:** Applying a log transformation (`np.log1p(SalePrice)`) to normalize target skewness, introducing interaction terms, or testing regularized models (**Ridge / Lasso Regression**) and tree-based ensembles (**Random Forest / Gradient Boosting**) to capture non-linear price dynamics.

---

## 4. Repository Structure & Quickstart

```text
homevista-house-price-prediction/
├── HomeVista_House_Price_Prediction.ipynb   # End-to-end Jupyter Notebook with EDA, modeling & visualizations
├── HousePricePrediction.csv                 # Raw dataset (2,919 property records)
├── HomeVista_Predictions.csv                # Generated price predictions for 1,459 unlabeled properties
├── requirements.txt                         # Python dependencies
└── README.md                                # Project documentation
