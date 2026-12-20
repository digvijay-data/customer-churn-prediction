"""Flask web app and JSON API for the churn model.

Run:  python app.py   (or: gunicorn app:app)
"""

import json
import os

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request

from src.config import ALLOWED_VALUES, METRICS_PATH
from src.pipeline.predict_pipeline import PredictPipeline, ValidationError

app = Flask(__name__)
application = app  # for WSGI servers that look for "application"
pipeline = PredictPipeline()

SAMPLE_CUSTOMERS = {
    "high": {
        "label": "New fibre customer, month-to-month",
        "values": {
            "gender": "Female", "SeniorCitizen": "0", "Partner": "No", "Dependents": "No",
            "tenure": "3", "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
            "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": "95.50", "TotalCharges": "280.00",
        },
    },
    "medium": {
        "label": "Senior, 5 months in, DSL",
        "values": {
            "gender": "Male", "SeniorCitizen": "1", "Partner": "Yes", "Dependents": "No",
            "tenure": "5", "PhoneService": "Yes", "MultipleLines": "Yes",
            "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "No",
            "PaymentMethod": "Mailed check", "MonthlyCharges": "62.10", "TotalCharges": "310.50",
        },
    },
    "low": {
        "label": "Loyal 5-year customer, 2-year contract",
        "values": {
            "gender": "Female", "SeniorCitizen": "0", "Partner": "Yes", "Dependents": "Yes",
            "tenure": "60", "PhoneService": "Yes", "MultipleLines": "Yes",
            "InternetService": "DSL", "OnlineSecurity": "Yes", "OnlineBackup": "Yes",
            "DeviceProtection": "Yes", "TechSupport": "Yes", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "No",
            "PaymentMethod": "Credit card (automatic)", "MonthlyCharges": "70.00",
            "TotalCharges": "4200.00",
        },
    },
}

LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Partner",
    "Dependents": "Dependents", "tenure_band": "Tenure (months)", "PhoneService": "Phone service",
    "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies", "Contract": "Contract",
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
}


def model_metrics():
    try:
        with open(METRICS_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def render(values=None, result=None, error=None):
    return render_template(
        "home.html",
        options=ALLOWED_VALUES,
        values=values or SAMPLE_CUSTOMERS["high"]["values"],
        samples=SAMPLE_CUSTOMERS,
        labels=LABELS,
        result=result,
        error=error,
        metrics=model_metrics(),
    )


@app.route("/")
def index():
    sample = request.args.get("sample")
    if sample in SAMPLE_CUSTOMERS:
        return render(values=SAMPLE_CUSTOMERS[sample]["values"])
    return render()


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render()
    values = request.form.to_dict()
    try:
        result = pipeline.predict_one(values)
    except ValidationError as e:
        return render(values=values, error=str(e)), 400
    return render(values=values, result=result)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object with the customer's fields"}), 400
    try:
        return jsonify(pipeline.predict_one(payload))
    except ValidationError as e:
        return jsonify({"error": str(e)}), 400


MAX_BATCH_ROWS = 5000


def _read_upload():
    file = request.files.get("file")
    if file is None or not file.filename:
        raise ValueError("Choose a CSV file to upload.")
    try:
        df = pd.read_csv(file, dtype={"SeniorCitizen": "Int64"})
    except Exception as e:  # malformed CSV
        raise ValueError(f"Could not read the CSV: {e}") from e
    if df.empty:
        raise ValueError("The CSV has no rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise ValueError(f"Please upload at most {MAX_BATCH_ROWS} rows.")
    return df


def _batch_summary(scored: pd.DataFrame) -> dict:
    return {
        "customers": int(len(scored)),
        "predicted_churners": int(scored["predicted_churn"].sum()),
        "high_risk": int((scored["risk_band"] == "High").sum()),
        "revenue_at_risk_12m": round(float(scored["revenue_at_risk_12m"].sum()), 2),
    }


@app.route("/batch", methods=["GET", "POST"])
def batch():
    if request.method == "GET":
        return render_template("batch.html", metrics=model_metrics())
    try:
        scored, errors = pipeline.predict_batch(_read_upload())
    except ValueError as e:
        return render_template("batch.html", error=str(e), metrics=model_metrics()), 400
    if scored.empty:
        return render_template("batch.html", error="No valid rows.", errors=errors, metrics=model_metrics()), 400
    if request.form.get("format") == "csv":
        return Response(scored.to_csv(index=False), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=churn_scores.csv"})
    return render_template("batch.html", rows=scored.head(50).to_dict(orient="records"),
                           summary=_batch_summary(scored), errors=errors, metrics=model_metrics(),
                           csv=scored.to_csv(index=False))


@app.route("/sample.csv")
def sample_csv():
    with open(os.path.join(os.path.dirname(__file__), "data", "sample_batch.csv")) as f:
        return Response(f.read(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=sample_batch.csv"})


@app.route("/api/predict-batch", methods=["POST"])
def api_predict_batch():
    try:
        scored, errors = pipeline.predict_batch(_read_upload())
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    if scored.empty:
        return jsonify({"error": "No valid rows", "row_errors": errors}), 400
    return jsonify({"summary": _batch_summary(scored), "row_errors": errors,
                    "results": json.loads(scored.to_json(orient="records"))})


@app.route("/health")
def health():
    m = model_metrics()
    return jsonify({"status": "ok", "model": m["best_model"] if m else None})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
