# Bangladesh Electricity Demand Prediction Using Machine Learning

An academic Machine Learning course project focused on predicting electricity demand in Bangladesh using historical hourly power generation and demand records from the Power Grid Company of Bangladesh (PGCB).

## Dataset

- **Source:** [PGCB Hourly Generation Dataset — UCI Machine Learning Repository (ID: 1175)](https://archive.ics.uci.edu/dataset/1175/pgcb+hourly+generation+)
- **Local Raw Data Path:** `data/raw/PGCB_date_power_demand.xlsx`

## Project Structure

```text
bangladesh-electricity-demand-prediction/
│
├── data/
│   ├── raw/                  # Original raw dataset (read-only)
│   └── processed/            # Cleaned and feature-engineered datasets
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb
│
├── src/
│   ├── preprocessing.py      # Data loading, cleaning, and chronological splitting
│   ├── feature_engineering.py# Time-based, lag, and rolling window features
│   ├── train.py              # Training regression models and saving artifacts
│   └── evaluate.py           # Evaluating saved models on test data
│
├── models/                   # Saved trained model files (.joblib)
├── results/                  # Evaluation metrics tables and prediction plots
├── requirements.txt          # Python package dependencies
└── README.md
```

## Environment Setup

### 1. Create a Python Virtual Environment

Open a terminal in the project root directory (`bangladesh-electricity-demand-prediction/`) and create a virtual environment named `.venv`:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
> If PowerShell blocks script execution, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once, or use Command Prompt below.

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

With the virtual environment activated, upgrade `pip` and install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Register the Virtual Environment with Jupyter (Optional, for EDA)

```bash
python -m ipykernel install --user --name=bd-electricity-ml --display-name "Python (BD Electricity ML)"
```

## Planned Methodology

### Models
Traditional machine learning regression algorithms:
1. **Linear Regression** (baseline model)
2. **Decision Tree Regressor**
3. **Random Forest Regressor**
4. **XGBoost Regressor**

### Train-Test Split Strategy
Because electricity demand is **time-series data**, random shuffling causes data leakage (future values leaking into the past). This project uses **chronological train-test splitting** so models are trained strictly on earlier historical data and evaluated on unseen future periods.

### Evaluation Metrics
- **MAE** (Mean Absolute Error)
- **MSE** (Mean Squared Error)
- **RMSE** (Root Mean Squared Error)
- **R²** (Coefficient of Determination)

## Project Workflow

1. **Exploratory Data Analysis (`notebooks/exploratory_data_analysis.ipynb`)** — Load the raw Excel dataset, inspect column names, data types, timestamps, missing values, duplicates, and temporal patterns.
2. **Preprocessing (`src/preprocessing.py`)** — Parse timestamps, sort chronologically, fix data types, handle missing or anomalous records, and save cleaned data to `data/processed/`.
3. **Feature Engineering (`src/feature_engineering.py`)** — Build time-series features (calendar features, lag demand values, rolling statistics) without introducing future data leakage.
4. **Model Training (`src/train.py`)** — Perform chronological train-test splitting, train all four regression models, and save trained models to `models/`.
5. **Evaluation (`src/evaluate.py`)** — Compute MAE, MSE, RMSE, and R² on the test set and export comparison tables and actual-vs-predicted plots to `results/`.
