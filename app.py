"""Flask web app and JSON API for the churn model.

Run:  python app.py   (or: gunicorn app:app)
"""

import json
import os

from flask import Flask, jsonify, render_template, request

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


@app.route("/health")
def health():
    m = model_metrics()
    return jsonify({"status": "ok", "model": m["best_model"] if m else None})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
