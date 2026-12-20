# Customer Churn Prediction

**Score a telecom customer's churn risk, see *why* the model thinks so, estimate the revenue at stake, and rank a whole customer list into a call list, from a Flask web app or a JSON API.**

An end-to-end machine-learning project on the IBM Telco Customer Churn dataset (7,043 customers). A modular training pipeline cleans the data, adds domain features, **tunes 8 classifiers with cross-validation**, picks the winner and a **decision threshold** without touching the test set, and saves them. The Flask app turns the model into something a retention team can use: churn probability, risk band, **revenue at risk**, the **model's own explanation (SHAP values)**, high-churn segments with a retention action each, and **batch scoring of a CSV** into a ranked call list.

![Tests](https://img.shields.io/badge/tests-23%20passing-brightgreen) ![Python](https://img.shields.io/badge/python-3.12%2B-blue) ![Flask](https://img.shields.io/badge/UI-Flask-000000) ![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20LightGBM%20%7C%20XGBoost%20%7C%20CatBoost-F7931E) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

[Problem](#the-problem) · [Solution](#how-it-solves-it) · [What's new in v2](#whats-new-in-v2) · [Tech stack](#tech-stack) · [Results](#results) · [Architecture](#architecture) · [Run it](#quick-start) · [API](#json-api) · [Deploy](#deploy)

![High-risk customer scored in the web app](docs/images/high_risk.png)

<details>
<summary>▶️ <b>Watch a short demo</b> (high-risk → medium-risk → loyal customer → "what if they sign a 2-year contract?" → batch scoring)</summary>

![Animated demo of the app](docs/images/demo.gif)

</details>

---

## The problem

A telecom operator loses about **1 in 4 customers** in this dataset (26.5%). Winning a new customer costs far more than keeping one, but retention budgets are limited: you can't call everyone or give everyone a discount. The team needs to know **who** is likely to leave, **why**, and **what to offer** them.

## How it solves it

1. **Cleans the data**: `TotalCharges` is stored as text and blank for 11 brand-new customers; it becomes numeric and is imputed. `Churn` becomes 1/0. The train/test split is stratified so both keep the 26.5% churn rate.
2. **Adds domain features** inside the saved preprocessing pipeline: number of protection/support add-ons, number of streaming services, average monthly spend (`TotalCharges / tenure`), *bill above own average* (a recent price rise), autopay flag and new-customer flag.
3. **Tunes and compares 8 models** (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost) with a 15-setting randomised search each and **5-fold cross-validation on the training set**. The winner is the best *cross-validated* ROC-AUC, so the test set is only used once, as an honest final check.
4. **Tunes the decision threshold**: only 26% of customers churn, so 0.5 is too strict. The threshold that maximises F1 on out-of-fold predictions (0.34) is saved with the model.
5. **Explains each prediction two ways**: the model's own per-customer contributions (TreeSHAP for CatBoost/LightGBM/XGBoost, coefficients for linear models), and the customer's high-churn segments (for example *Month-to-month: 43% churn vs 27% average*) with a concrete retention action each.
6. **Puts a number on it**: revenue at risk = churn probability × monthly charges × 12.
7. **Serves it** as a web form, a batch CSV page with a downloadable ranked call list, and a JSON API with validation.

## What's new in v2

| Area | v1 | v2 |
|---|---|---|
| Model selection | best test-set score (leaks the test set) | best 5-fold CV score on training data, tuned hyper-parameters |
| Features | 19 raw columns | + 6 engineered features |
| Threshold | 0.5 | tuned to 0.34 on out-of-fold predictions |
| Churners caught (recall) | 51% | **72%** |
| F1 (churn class) | 0.58 | **0.63** |
| Explanations | segment churn rates | + model SHAP contributions per customer |
| Business output | probability | + revenue at risk, contact/monitor recommendation |
| Scale | one customer at a time | + batch CSV scoring, ranked call list, `/api/predict-batch` |

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.12+ |
| Data | pandas, NumPy |
| ML | scikit-learn pipelines + RandomizedSearchCV, CatBoost, LightGBM, XGBoost, TreeSHAP contributions |
| Serving | Flask (web form + JSON API), gunicorn, Docker |
| Visuals | matplotlib (evaluation charts), Jinja2 + CSS (UI, no external CDN) |
| Quality | pytest (23 tests: data, trainer, threshold, explanations, batch scoring, Flask routes), ruff, GitHub Actions CI |

## Results

Each model was tuned on the 5,634 training customers (5-fold CV) and checked once on the **held-out 1,409 customers**:

| Model | CV ROC-AUC (selection) | Test ROC-AUC | Test F1 @ 0.5 |
|---|---|---|---|
| **CatBoost** (selected) | **0.850** | 0.846 | 0.59 |
| AdaBoost | 0.849 | 0.843 | 0.57 |
| XGBoost | 0.849 | 0.847 | 0.59 |
| Gradient Boosting | 0.849 | 0.847 | 0.58 |
| LightGBM | 0.849 | 0.848 | 0.60 |
| Random Forest | 0.848 | 0.845 | 0.58 |
| Logistic Regression | 0.847 | 0.846 | 0.59 |
| Decision Tree | 0.834 | 0.828 | 0.55 |

**Selected model on the test set, at the tuned threshold 0.34:**

| ROC-AUC | Recall (churners caught) | Precision | F1 | Accuracy | Brier score |
|---|---|---|---|---|---|
| 0.846 | **71.9%** | 56.4% | **0.63** | 77.8% | 0.135 |

- Out of 374 churners in the test set, the model flags **269**; it misses 105 and raises 208 false alarms (confusion matrix below).
- **Calling the riskiest 20% of customers reaches 51% of all churners; the riskiest 40% reaches 79%.** That is the number a retention manager plans a budget with.
- The tuned threshold trades a little accuracy (80.6% → 77.8%) for many more churners caught (52% → 72%), which is the right trade when a missed churner costs a year of revenue and a call costs a few minutes.
- The top seven models are within 0.003 CV ROC-AUC of each other: on this dataset, features and threshold matter more than the algorithm.

![Model comparison](docs/images/model_comparison.png)

![ROC curve and confusion matrix](docs/images/roc_confusion.png)

### What drives churn

![Churn rate by segment](docs/images/churn_by_segment.png)

New customers (0-6 months: 52% churn), month-to-month contracts (43%), electronic-cheque payers (46%), fibre customers (42%) and customers without Tech Support (42%) churn far more than the 27% average. Two-year contracts churn at just 3%.

## Screenshots

| High risk: 79.8%, $914 at risk, model factors | Batch scoring: 40 customers ranked into a call list |
|---|---|
| ![High risk](docs/images/high_risk.png) | ![Batch](docs/images/batch_scoring.png) |
| **Medium risk** | **What if? Same high-risk customer on a 2-year contract** |
| ![Medium risk](docs/images/medium_risk.png) | ![What if](docs/images/what_if_contract.png) |

The "what if" view is the most useful one for a retention team: change one field (contract, payment method, tech support) and see how much the risk and revenue at risk drop.

## Architecture

![Architecture diagram](docs/images/architecture.png)

```text
data/telco_customer_churn.csv
        │
        ▼
DataIngestion ──► DataTransformation ──► ModelTrainer (8 models tuned with 5-fold CV)
 clean + split      features + encode       best CV ROC-AUC, F1-tuned threshold
        │                 │                      │
        ▼                 ▼                      ▼
                 artifacts/  preprocessor.pkl · model.pkl · segment_churn_rates.json
                                   │
                                   ▼
          PredictPipeline (validate → predict → SHAP factors → revenue at risk)
                                   │
                     ┌─────────────┴─────────────┐
                     ▼                           ▼
        Web app (/, /batch)       JSON API (/api/predict, /api/predict-batch)
```

## Project structure

```text
customer-churn-prediction/
├── app.py                         # Flask app: web form, JSON API, health check
├── data/telco_customer_churn.csv  # IBM Telco Customer Churn dataset
├── artifacts/                     # trained model, preprocessor, metrics, segment churn rates
├── src/
│   ├── config.py                  # paths, feature lists, allowed values
│   ├── components/
│   │   ├── data_ingestion.py      # cleaning + stratified split
│   │   ├── features.py            # engineered features
│   │   ├── data_transformation.py # preprocessing pipeline
│   │   └── model_trainer.py       # CV tuning of 8 models, threshold, metrics
│   ├── pipeline/
│   │   ├── train_pipeline.py      # end-to-end training entry point
│   │   ├── predict_pipeline.py    # validation, prediction, batch scoring, revenue at risk
│   │   └── explain.py             # per-customer SHAP contributions
│   ├── exception.py · logger.py · utils.py
├── templates/                     # home.html (single customer), batch.html
├── data/sample_batch.csv          # 40 customers to try batch scoring
├── scripts/make_charts.py         # evaluation charts for this README
├── tests/                         # pytest suite
├── Dockerfile · render.yaml       # deployment
└── .github/workflows/ci.yml       # lint + tests on every push
```

## Quick start

```bash
git clone https://github.com/digvijay-data/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

python app.py                                      # http://127.0.0.1:5000
```

The trained model is committed, so the app works straight away. To retrain from scratch and redraw the charts:

```bash
python -m src.pipeline.train_pipeline   # ~6 minutes: tunes 8 models with 5-fold CV
python scripts/make_charts.py
```

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest -q
```

## JSON API

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 3,
  "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
  "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
  "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.5, "TotalCharges": 280
}'
```

```json
{
  "churn": true,
  "probability": 0.7976,
  "risk_band": "High",
  "threshold": 0.34,
  "revenue_at_risk_12m": 914.05,
  "model_factors": [
    {"feature": "tenure", "label": "Tenure (months)", "value": 3, "effect": 0.508, "direction": "raises risk"},
    {"feature": "new_customer", "label": "New customer (≤ 6 months)", "value": "Yes", "effect": 0.392, "direction": "raises risk"},
    {"feature": "InternetService", "label": "Internet service", "value": "Fiber optic", "effect": 0.355, "direction": "raises risk"}
  ],
  "drivers": [
    {"feature": "tenure_band", "value": "0-6", "segment_churn_rate": 0.5222, "overall_churn_rate": 0.2654,
     "lift": 1.97, "action": "Enrol in the first-90-days onboarding programme."},
    {"feature": "PaymentMethod", "value": "Electronic check", "segment_churn_rate": 0.4574, "...": "..."}
  ]
}
```

Missing or invalid fields return HTTP 400 with a message such as `Contract must be one of: Month-to-month, One year, Two year`.

**Batch**: `curl -F file=@data/sample_batch.csv http://127.0.0.1:5000/api/predict-batch` returns a summary (customers, predicted churners, high-risk count, total revenue at risk), every customer sorted by churn probability, and the rows that were skipped with the reason.

## Deploy

- **Render**: the repo includes `render.yaml`. Create a new Blueprint on [render.com](https://render.com) from this repo; it runs `gunicorn app:app` with `/health` as the health check.
- **Docker**: `docker build -t churn . && docker run -p 8000:8000 churn`, then open http://localhost:8000.

## Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 19 features (demographics, services, contract, billing) and the `Churn` label. Monetary values are in US dollars.

## Future improvements

- Cost-based threshold (cost of a call vs. value of a saved customer) instead of F1.
- Uplift modelling: who will respond to an offer, not just who will leave.
- An LLM retention assistant on top (see [customer-churn-llm](https://github.com/digvijay-data/customer-churn-llm)).

## Author

**Digvijay Chauhan** · [GitHub @digvijay-data](https://github.com/digvijay-data) · [LinkedIn](https://www.linkedin.com/in/digvijaychauhan219)

Licensed under the [MIT License](LICENSE).
