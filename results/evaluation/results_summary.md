# Model Evaluation Summary & Presentation Guide

**Project:** Bangladesh Electricity Demand Prediction Using Machine Learning (1-Hour-Ahead Forecasting)  
**Dataset:** PGCB Hourly Generation Dataset (2015–2025)  
**Test Split:** Chronological unseen test set (`2023-06-25 22:00:00` → `2025-06-17 12:00:00`, `17,343` hourly observations, `27` leakage-free features)  

---

## 1. Final Model Comparison (Test Set vs. Cross-Validation)

All metrics below are taken directly from `results/evaluation/model_comparison.csv` (sorted by test **RMSE** ascending) alongside the training-set `TimeSeriesSplit(n_splits=3)` CV RMSE and tuned hyperparameters from `models/training_summary.json`.

| Rank | Model | Test MAE (MW) | Test MSE (MW²) | Test RMSE (MW) | Test R² | CV RMSE Mean (MW) | Key Tuned Parameters |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **Linear Regression** | **177.29** | **65,636.58** | **256.20** | **0.9879** | **234.60** | `StandardScaler` + `LinearRegression` |
| 2 | **Random Forest** | 197.28 | 79,392.25 | 281.77 | 0.9853 | 388.66 | `n_estimators=100`, `max_depth=18`, `max_features=0.8`, `min_samples_leaf=4` |
| 3 | **XGBoost** | 200.51 | 83,016.30 | 288.13 | 0.9846 | 442.11 | `n_estimators=200`, `max_depth=4`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=1.0` |
| 4 | **Decision Tree** | 249.12 | 119,899.20 | 346.26 | 0.9778 | 431.60 | `max_depth=10`, `min_samples_leaf=5`, `min_samples_split=10` |
| 5 | **Naive Baseline (`demand_lag_1`)** | 357.43 | 226,513.47 | 475.93 | 0.9581 | — | Predicts $\hat{y}_t = y_{t-1}$ |

**Benchmark Takeaway:**  
All four machine learning models substantially outperform the Naive Persistence Baseline (`RMSE = 475.93 MW`, `MAE = 357.43 MW`). The best model (**Linear Regression**) reduces test RMSE by **46.2%** (`256.20 MW` vs. `475.93 MW`) and test MAE by **50.4%** (`177.29 MW` vs. `357.43 MW`) relative to the naive baseline.

---

## 2. Best Model Analysis: Why Linear Regression Outperformed Tree-Based Models

**Winner:** **Linear Regression** (`RMSE = 256.20 MW`, `MAE = 177.29 MW`, `R² = 0.9879`).

1. **Strong Autoregressive Linear Structure in 1-Hour-Ahead Forecasting:**  
   Because the feature set includes recent hourly lags (`demand_lag_1`, `demand_lag_2`, `demand_lag_3`), 1-hour and 24-hour differences (`demand_diff_1h`, `demand_diff_24h`), and rolling means (`demand_roll_mean_3h`, `demand_roll_mean_24h`), next-hour demand is largely a smooth linear combination of recent load levels plus cyclical hour/month/day-of-week adjustments.
2. **Tree Extrapolation Limit on Unseen Upward Demand Growth (Critical Finding):**  
   Bangladesh's electricity demand grew steadily over 2015–2025:
   - **Training set maximum (`2015-04-28` → `2023-06-25`):** `16,221.0 MW`
   - **Test set maximum (`2023-06-25` → `2025-06-17`):** `17,200.0 MW` (`83` test hours, or `0.48%` of the test set, exceeded `16,221.0 MW`).
   - **Tree-based models cannot extrapolate** beyond the target values seen in their training leaves:
     - **Random Forest** maxed out at `15,993.4 MW` (underpredicting those `>16,221 MW` hours by an average of `853.3 MW`).
     - **XGBoost** maxed out at `15,879.4 MW` (underpredicting by an average of `1,176.4 MW`).
     - **Decision Tree** maxed out at `16,031.0 MW` (underpredicting by an average of `751.0 MW`).
   - **Linear Regression** extrapolated smoothly up to `17,192.4 MW` (mean residual of only `90.2 MW` on those record-high hours), which is clearly visible in `03_actual_vs_predicted_14day_heatwave.png`, `04_actual_vs_predicted_scatter.png`, and `05_residual_distribution_and_timeline.png`.

---

## 3. Error & Residual Analysis Takeaways

1. **Residual Distribution (`05_residual_distribution_and_timeline.png`):**  
   Linear Regression residuals are tightly centered near `0 MW` with a roughly symmetric, bell-shaped distribution, whereas Random Forest shows systematic positive residuals (`actual > predicted`) during summer/heatwave peaks in 2024 and 2025.
2. **Error by Hour of Day (`06_error_by_hour_and_weekday.png`):**  
   - **Lowest MAE:** `03:00` (`123.50 MW`) — stable overnight baseload.  
   - **Highest MAE:** `18:00` (`295.06 MW`) — steep evening peak transition when residential lighting and cooling ramp up sharply.
3. **Error by Day of Week — Bangladesh Weekend Effect (`06_error_by_hour_and_weekday.png`):**  
   - **Bangladesh Weekend (Friday–Saturday):** **Friday** has the highest MAE (`219.83 MW`), followed by **Saturday** (`189.71 MW`).  
   - **Weekdays (Sunday–Thursday):** Lower and more consistent MAE (`157.23 MW` on Wednesday to `177.38 MW` on Sunday).  
   - Friday's elevated error reflects irregular prayer/holiday load shifts and sudden midday drops/rebounds.
4. **Top 10 Largest Errors (`top_10_largest_errors.csv`):**  
   - The single largest errors (`1,992 MW` to `2,692 MW`) occur on abrupt single-hour grid/reporting spikes or drops (e.g., `2023-12-22 14:00` jumping to `9,635 MW` then dropping to `6,814 MW` at `15:00` on a Friday, and `2024-03-31 06:00` dropping to `7,231 MW`). Because `demand_lag_1` heavily drives 1-hour-ahead predictions, sudden grid outages or sensor anomalies cause one-step-ahead overshoot/undershoot.
5. **Feature Importance (`07_feature_importance.png`):**  
   - Across Random Forest, XGBoost, and Linear Regression, **`demand_lag_1`** and **`demand_roll_mean_3h`** / **`demand_lag_24`** dominate, confirming that short-term autoregressive inertia and 24-hour daily seasonality are the primary drivers of hourly load.

---

## 4. Slide-by-Slide Presentation Outline

| Slide | Title | Key Talking Points | Exact Chart(s) to Embed |
| :---: | :--- | :--- | :--- |
| **1** | **Title & Problem Statement** | 1-hour-ahead electricity demand forecasting for Bangladesh (PGCB, 2015–2025) to support grid dispatch and peak planning. | *(Title slide — no chart)* |
| **2** | **Dataset & Data Quality (EDA)** | 10 years of hourly PGCB data (`demand_mw`), missing-value timeline, and right-skewed/bimodal demand distribution. | `results/eda/01_missing_data_timeline.png`<br>`results/eda/02_demand_distribution.png` |
| **3** | **Long-Term Growth & Temporal Patterns** | Steady multi-year demand growth (2015–2025) and strong diurnal/seasonal cycles (afternoon/evening peaks, summer heatwaves). | `results/eda/04_long_term_trends.png`<br>`results/eda/05_hourly_load_curve.png` |
| **4** | **Bangladesh Calendar & Seasonality** | Distinct **Friday–Saturday weekend** dip vs. Sun–Thu workweek; April–September peak cooling season. | `results/eda/06_day_of_week_pattern.png`<br>`results/eda/08_hour_month_heatmap.png` |
| **5** | **Feature Engineering & Leakage-Free Split** | 27 leakage-free features (cyclical time, lags 1–168h, rolling stats); chronological 80/20 split (`2015–2023` train, `2023–2025` test) + `TimeSeriesSplit` CV. | `results/eda/03_correlation_heatmap.png` |
| **6** | **Model Comparison & Baseline Benchmark** | All 4 ML models beat Naive Baseline (`RMSE 475.93 MW`); **Linear Regression wins** (`RMSE 256.20 MW`, `MAE 177.29 MW`, `R² = 0.9879`). | `results/evaluation/01_model_comparison_metrics.png` |
| **7** | **Actual vs. Predicted: Full Horizon & April 2024 Heatwave** | Linear Regression tracks 2023–2025 growth and the `17,200 MW` April 2024 heatwave peak; tree models cap below `16,031 MW`. | `results/evaluation/02_actual_vs_predicted_overview.png`<br>`results/evaluation/03_actual_vs_predicted_14day_heatwave.png` |
| **8** | **Why Linear Regression Beat Trees (Extrapolation)** | Scatter & residual timeline prove tree models cannot extrapolate above training max (`16,221 MW`), whereas Linear Regression extrapolates cleanly. | `results/evaluation/04_actual_vs_predicted_scatter.png`<br>`results/evaluation/05_residual_distribution_and_timeline.png` |
| **9** | **Error Analysis & Feature Importance** | Highest MAE at `18:00` (`295.06 MW`) and on **Friday** (`219.83 MW`); `demand_lag_1` & `demand_roll_mean_3h` are top features; outliers are sudden grid drops. | `results/evaluation/06_error_by_hour_and_weekday.png`<br>`results/evaluation/07_feature_importance.png` |
| **10** | **Conclusion & Future Work** | Linear Regression is best for 1-hour-ahead load with upward trend; future work: add weather/temperature data, hybrid trend+tree residual models, and holiday flags. | *(Summary takeaways + metrics table)* |

