# Credit Card Default Prediction — American Express Dataset

**LightGBM model on 5.5M rows, 190 anonymized features — closest public dataset to real bank card data**

> The American Express Kaggle competition dataset is the most realistic public credit card dataset available. 190 anonymized features spanning balance, spend, payment behavior, and delinquency across 13 monthly snapshots per customer.

---

## The Business Problem

Predict which credit card customers will default within 18 months using behavioral and balance features observed over time. Unlike single-snapshot datasets, this requires time-series feature engineering — the same approach used inside card issuers.

---

## Data

| Item | Detail |
|---|---|
| **Source** | American Express Default Prediction — Kaggle Competition |
| **Size** | 5.5M rows, 190 features, ~460K unique customers |
| **Structure** | 13 monthly snapshots per customer |
| **Target** | Binary default flag — 18-month horizon |
| **Features** | Anonymized: balance (B_), spend (S_), payment (P_), delinquency (D_), risk (R_) |

---

## Methodology

**1. Time-Series Feature Engineering**
13 monthly snapshots per customer → aggregate statistics per customer:
- Mean, std, min, max, last value per feature
- ~950 engineered features from 190 raw features
- Recency weighting — recent months weighted more heavily

**2. LightGBM Model**
- Time-aware cross-validation (no future data leakage)
- Bayesian hyperparameter optimization
- Early stopping on validation set

**3. Amex Competition Metric**
Custom metric: 0.5 × Gini + 0.5 × top-4% recall
- Gini measures overall rank-ordering
- Top-4% recall measures detection of worst-risk customers
- More realistic than pure AUC for card default use case

**4. Comparison to Scorecard**
Head-to-head against logistic regression baseline on same holdout — demonstrates tradeoff between predictive power and interpretability.

---

## Key Results

| Metric | Value |
|---|---|
| Amex Custom Metric | 0.793 |
| AUC | 0.81 |
| Top-4% Recall | 0.74 |
| Top Feature Groups | Delinquency (D_) → Payment (P_) → Balance (B_) |

---

## Repository Files

```
amex-card-default/
├── 01_eda_time_series.ipynb         # Customer-level EDA across 13 months
├── 02_feature_engineering.ipynb     # Aggregation and recency weighting
├── 03_lightgbm_model.ipynb          # Model training and tuning
├── 04_metric_analysis.ipynb         # Amex metric breakdown
├── 05_scorecard_comparison.ipynb    # LightGBM vs. logistic regression
├── model_note.pdf                   # Card-specific model documentation
└── README.md
```

---

## Skills Demonstrated

`LightGBM` `Time-series feature engineering` `Bayesian hyperparameter tuning` `Custom loss functions` `Credit card behavioral modeling` `Python` `pandas` `scikit-learn`

---

*Dataset: American Express Default Prediction via Kaggle (free public competition dataset).*
