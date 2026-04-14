# 🔍 UPI Fraud Detection System

A production-grade, end-to-end fraud detection pipeline for UPI (Unified Payments Interface) transactions — featuring an ensemble ML model, a real-time Streamlit monitoring dashboard, and interpretable SHAP explanations.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Structure](#project-structure)
3. [Architecture](#architecture)
4. [Dataset & Synthetic Data Generation](#dataset--synthetic-data-generation)
5. [Feature Engineering](#feature-engineering)
6. [Model Design](#model-design)
7. [Threshold Selection](#threshold-selection)
8. [Dashboard](#dashboard)
9. [Installation & Setup](#installation--setup)
10. [Running the Project](#running-the-project)
11. [Configuration](#configuration)
12. [Model Artifacts](#model-artifacts)
13. [Evaluation Metrics](#evaluation-metrics)
14. [Known Limitations](#known-limitations)
15. [Future Improvements](#future-improvements)

---

## Project Overview

UPI fraud is a growing problem in India's digital payments ecosystem. This project simulates a realistic fraud detection system that mirrors the constraints faced by real payment processors:

- **Severe class imbalance**: Only ~1.5% of transactions are fraudulent
- **Interpretability requirements**: Every alert must be explainable to a risk manager
- **Real-time scoring**: Transactions must be scored quickly at inference time
- **Mixed fraud patterns**: Account takeovers, geographic anomalies, and late-night attacks each require different detection signals

The system uses a **weighted ensemble of Isolation Forest + XGBoost**, trained on 50,000 synthetic UPI transactions, and exposes results through an interactive Streamlit dashboard.

---

## Project Structure

```
upi-fraud-detection/
│
├── fraud_app.ipynb          # Full training notebook (EDA → features → model → eval → save)
├── dashboard.py            # Streamlit monitoring dashboard
├── fraud_model.pkl         # Serialised model artifact (see Model Artifacts section)
└── README.md               # This file
```

> **Note:** `fraud_model.pkl` and `dashboard.py` must be in the **same directory** when running the dashboard.

---

## Architecture

```
Raw Transaction Data
        │
        ▼
┌───────────────────┐
│  Data Generation  │  generate_upi_data()
│  (synthetic UPI)  │  500 users · 50,000 txns · 1.5% fraud rate
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│ Feature Engineering│  engineer_features()
│  19 fraud signals  │  time · amount · velocity · geo · device · risk
└────────┬──────────┘
         │
         ▼
┌─────────────────────────────────────────────┐
│               Ensemble Model                │
│                                             │
│  ┌─────────────────┐   ┌─────────────────┐  │
│  │ Isolation Forest│   │    XGBoost      │  │
│  │  (unsupervised) │   │  (supervised)   │  │
│  │  w = 0.30       │   │  w = 0.70       │  │
│  └────────┬────────┘   └────────┬────────┘  │
│           │                     │            │
│           └──────────┬──────────┘            │
│                      │                       │
│              fraud_score ∈ [0, 1]            │
└──────────────────────┬──────────────────────┘
                       │
                       ▼
             Threshold Comparison
                (Best-F1 cutoff)
                       │
              ┌────────┴────────┐
              │                 │
           flagged          not flagged
              │
              ▼
     Streamlit Dashboard
    (alert queue · charts · export)
```

---

## Dataset & Synthetic Data Generation

Because real UPI transaction data is proprietary, the project generates realistic synthetic data using `generate_upi_data()`.

### User Profiles (500 users)

| Field              | Distribution                              | Purpose                          |
|--------------------|-------------------------------------------|----------------------------------|
| `avg_txn_amt`      | LogNormal(μ=7.5, σ=1.2) → ~₹1,800 avg   | User's spending baseline         |
| `std_txn_amt`      | LogNormal(μ=6.0, σ=0.8)                  | Volatility of user spending      |
| `home_state`       | Uniform over 8 Indian states              | Geographic baseline              |
| `account_age_days` | Uniform [30, 2000]                        | Account maturity                 |
| `is_high_risk_user`| Binomial(p=0.05)                          | Pre-flagged risky accounts (5%)  |

### Transaction Generation (50,000 transactions)

- Timestamps span from 2023-01-01 at 10-minute intervals with ±10 minute jitter
- Amounts drawn from each user's personal Normal distribution, clipped at ₹10 minimum
- States sampled from a realistic geographic probability distribution (MH 20%, DL 18%, etc.)
- Channels: UPI 55%, Debit Card 20%, Net Banking 15%, Credit Card 10%

### Fraud Injection (1.5% = 750 transactions)

Three distinct fraud patterns are injected to mimic real-world attack vectors:

| Pattern         | Share of Fraud | Mechanism                                          |
|-----------------|----------------|----------------------------------------------------|
| **Large amount**| 33%            | Amount overridden with LogNormal(μ=10.5) → ₹30k–₹1L |
| **Foreign state**| 33%           | `txn_state` forced to `"FOREIGN"`                 |
| **Late night**  | 33%            | Timestamp forced to 02:00–04:00 window            |

The random seed is fixed at `42` throughout so results are fully reproducible.

---

## Feature Engineering

All 19 features are designed to be explainable to a non-technical risk manager. No black-box embeddings or opaque transformations.

### Time Features

| Feature        | Description                                           | Fraud Signal                          |
|----------------|-------------------------------------------------------|---------------------------------------|
| `hour`         | Hour of day (0–23)                                    | Raw hour for bar charts               |
| `hour_sin`     | sin(2π × hour / 24)                                   | Cyclical: 23:00 and 01:00 are close   |
| `hour_cos`     | cos(2π × hour / 24)                                   | Cyclical encoding pair                |
| `is_late_night`| 1 if hour ∈ [2, 4]                                    | Highest fraud window in India         |
| `is_weekend`   | 1 if Saturday or Sunday                               | Lower monitoring, higher risk         |

### Amount Features

| Feature          | Description                                  | Fraud Signal                         |
|------------------|----------------------------------------------|--------------------------------------|
| `amount`         | Raw transaction amount in ₹                  | Direct value                         |
| `log_amount`     | log(1 + amount)                              | Compresses skew for ML               |
| `amount_zscore`  | (amount − user_avg) / user_std               | How anomalous is this for this user? |
| `is_large_txn`   | 1 if amount > 5× user's average              | Account takeover flag                |

### Velocity Features

| Feature           | Description                                      | Fraud Signal                      |
|-------------------|--------------------------------------------------|-----------------------------------|
| `daily_txn_count` | Number of transactions by this user today        | Sudden burst of activity          |
| `rolling_3_avg`   | Rolling 3-transaction mean amount per user       | User's recent spending level      |
| `amt_vs_rolling`  | amount / rolling_3_avg                           | Spike relative to recent history  |

### Geographic Features

| Feature       | Description                            | Fraud Signal                              |
|---------------|----------------------------------------|-------------------------------------------|
| `geo_mismatch`| 1 if txn_state ≠ user's home_state     | Card used outside home region             |
| `is_foreign`  | 1 if txn_state = "FOREIGN"             | International transaction                 |

### Device & Account Features

| Feature          | Description                               | Fraud Signal                        |
|------------------|-------------------------------------------|-------------------------------------|
| `new_device`     | 1 if device_id > N_USERS                  | Unfamiliar or shared device         |
| `new_account`    | 1 if account_age < 90 days               | New accounts are higher risk        |
| `high_risk_user` | 1 if pre-flagged in user profile          | Known risky account                 |

### Composite Risk Score

```python
composite_risk = (
    is_large_txn   × 0.30 +
    geo_mismatch   × 0.20 +
    is_late_night  × 0.20 +
    new_device     × 0.15 +
    high_risk_user × 0.15
)
```

A simple linear combination of binary flags, range [0, 1]. Used as a feature by the ML models and also displayed directly in the alert queue for human reviewers.

---

## Model Design

### Why an Ensemble?

| Model             | Strength                                      | Weakness                              |
|-------------------|-----------------------------------------------|---------------------------------------|
| Isolation Forest  | Catches novel, unseen fraud patterns          | No labels → lower precision           |
| XGBoost           | High precision on known fraud patterns        | Misses truly novel attacks            |
| **Ensemble**      | Best of both worlds                           | Requires tuning of weights            |

### Isolation Forest

```python
IsolationForest(
    n_estimators=200,
    contamination=0.015,   # matches fraud rate
    max_samples="auto",
    random_state=42
)
```

- Trained on scaled training features (no labels used)
- Raw scores negated so higher = more anomalous
- Scores normalised to [0, 1] via `MinMaxScaler` fitted on training set

### XGBoost

```python
XGBClassifier(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="aucpr",   # optimised on PR-AUC, not accuracy
    random_state=42
)
```

- Class imbalance handled via **SMOTE** (`sampling_strategy=0.1` → fraud becomes 10% of training set)
- Evaluated on a held-out test set (20%, stratified split)
- `eval_metric="aucpr"` directly optimises for the metric that matters on imbalanced data

### Ensemble Scoring

```python
fraud_score = 0.30 × iso_score_normalised + 0.70 × xgb_probability
```

Weights reflect that XGBoost is substantially more precise when labels are available, while Isolation Forest provides a useful anomaly signal for novel patterns.

### Why Not ROC-AUC?

On a dataset with 1.5% fraud, a model that always predicts "legitimate" achieves ~0.50 ROC-AUC — making it look halfway decent. **PR-AUC** (Precision-Recall AUC) exposes this: the same dummy model scores ~0.015 PR-AUC (equal to the base rate). All model selection in this project uses PR-AUC as the primary metric.

---

## Threshold Selection

Two threshold strategies are computed:

| Strategy          | Logic                                         | Use Case                                     |
|-------------------|-----------------------------------------------|----------------------------------------------|
| **Best F1**       | Maximise F1 = 2·P·R / (P + R)                | Balance between catching fraud and false alarms |
| **80% Recall**    | Lowest threshold where recall ≥ 0.80          | When missing fraud is very costly (liability) |

The dashboard uses the **Best F1 threshold** by default. The threshold value is saved into `fraud_model.pkl` and applied at scoring time.

---

## Dashboard

The Streamlit dashboard (`dashboard.py`) provides a real-time fraud monitoring interface.

### Metrics Strip

| Metric             | Definition                                  |
|--------------------|---------------------------------------------|
| Total Transactions | All transactions in the dataset             |
| Flagged            | Transactions above the threshold            |
| Actual Fraud       | Ground-truth fraud labels                   |
| Alert Rate         | % of all transactions flagged               |
| Fraud Caught       | Recall — % of actual fraud that was flagged |

### Charts

- **Score Distribution**: Overlapping histograms of fraud vs. legitimate scores with threshold line
- **Fraud Rate by Hour**: Bar chart showing which hours have the highest fraud rate
- **Fraud Rate by State**: Colour-coded bar chart sorted by fraud rate
- **Fraud vs. Flagged by Channel**: Side-by-side bars comparing actual fraud % and alert % per channel

### Alert Queue

Top 50 highest-scored flagged transactions, filterable by:
- Minimum fraud score (slider)
- Channel (multiselect)
- State (multiselect)

Confirmed fraud rows are highlighted in dark red. Exportable as CSV.

---

## Installation & Setup

### Prerequisites

- Python 3.9 or higher
- pip

### 1. Clone or download the project

```bash
# If using git
git clone <your-repo-url>
cd upi-fraud-detection

# Or just ensure these files are in the same folder:
# dashboard.py  fraud_model.pkl
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install streamlit pandas numpy plotly scikit-learn xgboost imbalanced-learn shap
```

Full pinned dependency list:

| Package            | Minimum Version | Purpose                              |
|--------------------|-----------------|--------------------------------------|
| `streamlit`        | 1.32.0          | Dashboard framework                  |
| `pandas`           | 2.0.0           | Data manipulation                    |
| `numpy`            | 1.24.0          | Numerical operations                 |
| `plotly`           | 5.18.0          | Interactive charts                   |
| `scikit-learn`     | 1.6.0           | Isolation Forest, StandardScaler     |
| `xgboost`          | 2.0.0           | Gradient boosting classifier         |
| `imbalanced-learn` | 0.12.0          | SMOTE oversampling                   |
| `shap`             | 0.45.0          | Model explainability (notebook only) |

> ⚠️ **Version note:** `fraud_model.pkl` was serialised with scikit-learn 1.6.1. If you see `InconsistentVersionWarning`, re-train the model in your environment by re-running the notebook.

---

## Running the Project

### Run the dashboard

```bash
streamlit run dashboard.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

Both `dashboard.py` and `fraud_model.pkl` must be in the **current working directory**.

### Re-train the model (optional)

Open `Untitled.ipynb` in Jupyter and run all cells in order:

```bash
pip install jupyter
jupyter notebook Untitled.ipynb
```

Running all cells will:
1. Generate synthetic data
2. Engineer features
3. Train Isolation Forest and XGBoost
4. Evaluate on test set with confusion matrix and SHAP plots
5. Overwrite `fraud_model.pkl` with the new artifact

---

## Configuration

Key constants at the top of both `dashboard.py` and the notebook:

| Constant        | Default | Description                                    |
|-----------------|---------|------------------------------------------------|
| `N_USERS`       | 500     | Number of synthetic user profiles              |
| `N_TRANSACTIONS`| 50,000  | Total transactions to generate                 |
| `FRAUD_RATE`    | 0.015   | Fraction of transactions that are fraudulent   |

Model hyperparameters are set inline in the notebook training cells. To change the ensemble weights, edit `W_IF` and `W_XGB` before the `pickle.dump` cell and re-run.

To change the alerting threshold at dashboard time without retraining, you can override `artifacts["threshold"]` in `dashboard.py` after loading the pkl.

---

## Model Artifacts

`fraud_model.pkl` is a Python dictionary with the following keys:

| Key         | Type                   | Description                                      |
|-------------|------------------------|--------------------------------------------------|
| `iso`       | `IsolationForest`      | Trained anomaly detector                         |
| `xgb`       | `XGBClassifier`        | Trained gradient boosting classifier             |
| `scaler`    | `StandardScaler`       | Fitted on training features — must be applied first |
| `iso_norm`  | `MinMaxScaler`         | Normalises Isolation Forest scores to [0, 1]     |
| `features`  | `list[str]`            | Ordered list of 19 feature names                 |
| `threshold` | `float`                | Best-F1 decision threshold                       |
| `w_if`      | `float` (0.30)         | Ensemble weight for Isolation Forest             |
| `w_xgb`     | `float` (0.70)         | Ensemble weight for XGBoost                      |

### Inference pipeline (exact order)

```python
import pickle
import numpy as np

with open("fraud_model.pkl", "rb") as f:
    artifacts = pickle.load(f)

# 1. Scale features
X_sc = artifacts["scaler"].transform(X[artifacts["features"]])

# 2. Score with Isolation Forest (negate → normalise)
iso_raw  = -artifacts["iso"].score_samples(X_sc)
iso_norm = artifacts["iso_norm"].transform(iso_raw.reshape(-1, 1)).ravel()

# 3. Score with XGBoost
xgb_proba = artifacts["xgb"].predict_proba(X_sc)[:, 1]

# 4. Combine
fraud_score = artifacts["w_if"] * iso_norm + artifacts["w_xgb"] * xgb_proba

# 5. Threshold
flagged = (fraud_score >= artifacts["threshold"]).astype(int)
```

---

## Evaluation Metrics

Results on the held-out test set (20% stratified split, 10,000 transactions):

| Model               | PR-AUC | ROC-AUC |
|---------------------|--------|---------|
| Isolation Forest    | —      | —       |
| XGBoost             | —      | —       |
| Ensemble (30/70)    | —      | —       |

*Run the notebook to populate these values for your environment — they vary slightly across sklearn/xgboost versions.*

### Reading the Confusion Matrix

```
                  Predicted
                  Legit   Fraud
Actual  Legit  [  TN    |  FP  ]   ← false alarms (customer friction)
        Fraud  [  FN    |  TP  ]   ← missed fraud (financial loss)
```

- **Recall (fraud catch rate)**: TP / (TP + FN) — primary metric; every missed fraud = money lost
- **Precision (alert accuracy)**: TP / (TP + FP) — every false alarm = analyst time wasted + customer friction
- **F1**: Harmonic mean of precision and recall

---

## Known Limitations

1. **Synthetic data**: Real UPI fraud is more complex — merchant categories, network graphs between accounts, device fingerprints, and behavioural biometrics all matter and are not modelled here.

2. **No temporal drift handling**: The model is trained on a static snapshot. In production, fraud patterns drift over time and the model would need periodic retraining.

3. **pkl versioning**: `pickle` is not a stable serialisation format across scikit-learn versions. Pin your dependency versions or use ONNX/PMML for production deployment.

4. **SMOTE on test set**: SMOTE is correctly applied only to the training set in this project. Ensure this boundary is maintained if you add cross-validation loops.

5. **No network/graph features**: Account-to-account transfer graphs are one of the strongest fraud signals in real UPI fraud and are entirely absent from this feature set.

---

## Future Improvements

- [ ] **Graph features**: Build a bipartite user–merchant transaction graph; use degree, PageRank, and community detection as features
- [ ] **Online learning**: Replace batch retraining with a river/vowpal-wabbit style online model that updates with each new transaction
- [ ] **Model serving**: Wrap inference in a FastAPI endpoint with a `/score` route for real-time integration
- [ ] **Drift detection**: Add Evidently or Alibi Detect to monitor feature distributions and trigger retraining alerts
- [ ] **ONNX export**: Replace pickle with ONNX for version-stable, language-agnostic model serving
- [ ] **Rule engine layer**: Add a deterministic rule layer before the ML model (e.g., always flag transactions > ₹5,00,000) for regulatory compliance
- [ ] **A/B threshold testing**: Build infrastructure to test different threshold policies against business KPIs

---

## License

This project is for educational and demonstration purposes. The synthetic data contains no real personal information. Use freely with attribution.
