# Customer Churn Prediction

**Score a telecom customer's churn risk, see *why* they are at risk, and get the retention action to take, from a Flask web app or a JSON API.**

An end-to-end machine-learning project on the IBM Telco Customer Churn dataset (7,043 customers). A modular training pipeline cleans the data, builds a preprocessing pipeline, trains and compares 8 classifiers, and saves the winner. The Flask app turns the model into something a retention team can use: a churn probability, a Low / Medium / High risk band, the customer's high-churn attributes, and a concrete action for each.

![Tests](https://img.shields.io/badge/tests-17%20passing-brightgreen) ![Python](https://img.shields.io/badge/python-3.12%2B-blue) ![Flask](https://img.shields.io/badge/UI-Flask-000000) ![scikit-learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20LightGBM%20%7C%20XGBoost%20%7C%20CatBoost-F7931E) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

[Problem](#the-problem) · [Solution](#how-it-solves-it) · [Tech stack](#tech-stack) · [Results](#results) · [Architecture](#architecture) · [Run it](#quick-start) · [API](#json-api) · [Deploy](#deploy)

![High-risk customer scored in the web app](docs/images/high_risk.png)

<details>
<summary>▶️ <b>Watch a short demo</b> (high-risk → medium-risk → loyal customer → "what if they sign a 2-year contract?")</summary>

![Animated demo of the app](docs/images/demo.gif)

</details>

---

## The problem

A telecom operator loses about **1 in 4 customers** in this dataset (26.5%). Winning a new customer costs far more than keeping one, but retention budgets are limited: you can't call everyone or give everyone a discount. The team needs to know **who** is likely to leave, **why**, and **what to offer** them.

## How it solves it

1. **Cleans the data**: `TotalCharges` is stored as text and blank for 11 brand-new customers; it becomes numeric and is imputed. `Churn` becomes 1/0. The train/test split is stratified so both keep the 26.5% churn rate.
2. **Preprocesses** with a scikit-learn `ColumnTransformer` (median imputation + scaling for 3 numeric columns, mode imputation + one-hot for 16 categorical columns), saved as `artifacts/preprocessor.pkl` so serving uses exactly the training transformations.
3. **Trains and compares 8 models** (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost) and picks the winner by **ROC-AUC**. Accuracy alone is misleading here: a model that predicts "stays" for everyone is already 73% accurate.
4. **Explains each prediction**: every attribute of the customer whose segment churns at least 25% more than average is listed as a risk driver (for example, *Month-to-month: 43% churn vs 27% average*), computed from the training data.
5. **Recommends an action** for each driver (contract upgrade offer, autopay nudge, free Tech Support trial, onboarding programme...).
6. **Serves it** as a web form and a JSON API, with input validation and a health check.

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.12+ |
| Data | pandas, NumPy |
| ML | scikit-learn pipelines, LightGBM, XGBoost, CatBoost |
| Serving | Flask (web form + JSON API), gunicorn, Docker |
| Visuals | matplotlib (evaluation charts), Jinja2 + CSS (UI, no external CDN) |
| Quality | pytest (17 tests: data, trainer, predictions, Flask routes), ruff, GitHub Actions CI |

## Results

All 8 models were trained on the same 5,634 customers and scored on the same **held-out 1,409 customers**:

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **LightGBM** (selected) | **0.844** | 80.2% | 0.66 | 0.51 | 0.58 |
| XGBoost | 0.844 | 80.1% | 0.65 | 0.53 | 0.58 |
| Gradient Boosting | 0.843 | 80.6% | 0.67 | 0.52 | 0.59 |
| AdaBoost | 0.843 | 80.2% | 0.65 | 0.55 | 0.59 |
| Random Forest | 0.842 | 80.0% | 0.66 | 0.51 | 0.58 |
| Logistic Regression | 0.842 | 80.6% | 0.66 | 0.56 | 0.60 |
| CatBoost | 0.840 | 79.6% | 0.64 | 0.52 | 0.58 |
| Decision Tree | 0.835 | 79.3% | 0.64 | 0.51 | 0.57 |

![Model comparison](docs/images/model_comparison.png)

![ROC curve and confusion matrix](docs/images/roc_confusion.png)

**Reading the results honestly**

- The top six models are within 0.002 ROC-AUC of each other, so the choice of algorithm matters much less than the features. Logistic Regression is a perfectly good, more explainable alternative.
- At the default 0.5 threshold the model catches about half of the churners (recall 0.51) with 2 in 3 flagged customers really leaving (precision 0.66). A retention team that can afford more calls should lower the threshold to catch more churners.
- An earlier version of this README reported 82.1% accuracy from a single, non-stratified split. The numbers above come from a stratified split and are the ones the tests check (`ROC-AUC >= 0.83`).

### What drives churn

![Churn rate by segment](docs/images/churn_by_segment.png)

New customers (0-6 months: 52% churn), month-to-month contracts (43%), electronic-cheque payers (46%), fibre customers (42%) and customers without Tech Support (42%) churn far more than the 27% average. Two-year contracts churn at just 3%.

## Screenshots

| High risk (73.8%) | Medium risk (41.2%) |
|---|---|
| ![High risk](docs/images/high_risk.png) | ![Medium risk](docs/images/medium_risk.png) |
| **Low risk (1.3%)** | **What if? Same customer on a 2-year contract (13.1%)** |
| ![Low risk](docs/images/low_risk.png) | ![What if](docs/images/what_if_contract.png) |

The "what if" view is the most useful one for a retention team: moving the high-risk customer from month-to-month to a two-year contract cuts the predicted churn probability from 73.8% to 13.1%.

## Architecture

![Architecture diagram](docs/images/architecture.png)

```text
data/telco_customer_churn.csv
        │
        ▼
DataIngestion ──► DataTransformation ──► ModelTrainer (8 models, best by ROC-AUC)
 clean + split      ColumnTransformer       metrics.json
        │                 │                      │
        ▼                 ▼                      ▼
                 artifacts/  preprocessor.pkl · model.pkl · segment_churn_rates.json
                                   │
                                   ▼
                     PredictPipeline (validate → predict → explain)
                                   │
                     ┌─────────────┴─────────────┐
                     ▼                           ▼
             Web form (/ , /predict)     JSON API (/api/predict, /health)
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
│   │   ├── data_transformation.py # preprocessing pipeline
│   │   └── model_trainer.py       # 8-model comparison, metrics
│   ├── pipeline/
│   │   ├── train_pipeline.py      # end-to-end training entry point
│   │   └── predict_pipeline.py    # validation, prediction, risk drivers, actions
│   ├── exception.py · logger.py · utils.py
├── templates/home.html            # UI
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
python -m src.pipeline.train_pipeline   # ~10 seconds, prints every model's metrics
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
  "probability": 0.738,
  "risk_band": "High",
  "drivers": [
    {"feature": "tenure_band", "value": "0-6", "segment_churn_rate": 0.5222, "overall_churn_rate": 0.2654,
     "lift": 1.97, "action": "Enrol in the first-90-days onboarding programme."},
    {"feature": "PaymentMethod", "value": "Electronic check", "segment_churn_rate": 0.4574, "...": "..."}
  ]
}
```

Missing or invalid fields return HTTP 400 with a message such as `Contract must be one of: Month-to-month, One year, Two year`.

## Deploy

- **Render**: the repo includes `render.yaml`. Create a new Blueprint on [render.com](https://render.com) from this repo; it runs `gunicorn app:app` with `/health` as the health check.
- **Docker**: `docker build -t churn . && docker run -p 8000:8000 churn`, then open http://localhost:8000.

## Dataset

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 19 features (demographics, services, contract, billing) and the `Churn` label. Monetary values are in US dollars.

## Future improvements

- Tune the decision threshold on a validation split for a given retention budget.
- SHAP values for per-customer explanations from the model itself.
- Batch scoring of a CSV of customers.
- An LLM retention assistant on top (see [customer-churn-llm](https://github.com/digvijay-data/customer-churn-llm)).

## Author

**Digvijay Chauhan** · [GitHub @digvijay-data](https://github.com/digvijay-data) · [LinkedIn](https://www.linkedin.com/in/digvijaychauhan219)

Licensed under the [MIT License](LICENSE).
