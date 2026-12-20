import pytest

from app import SAMPLE_CUSTOMERS
from src.config import METRICS_PATH
from src.pipeline.predict_pipeline import (
    CustomData,
    PredictPipeline,
    ValidationError,
    risk_band,
    tenure_band,
)


@pytest.mark.parametrize("key,band", [("high", "High"), ("medium", "Medium"), ("low", "Low")])
def test_sample_customers_land_in_expected_band(key, band):
    result = PredictPipeline().predict_one(SAMPLE_CUSTOMERS[key]["values"])
    assert result["risk_band"] == band
    assert 0 <= result["probability"] <= 1


def test_high_risk_customer_gets_drivers_with_actions():
    result = PredictPipeline().predict_one(SAMPLE_CUSTOMERS["high"]["values"])
    features = {d["feature"] for d in result["drivers"]}
    assert "Contract" in features
    assert all(d["segment_churn_rate"] > d["overall_churn_rate"] for d in result["drivers"])
    assert all(d["action"] for d in result["drivers"])


def test_longer_contract_lowers_risk():
    base = dict(SAMPLE_CUSTOMERS["high"]["values"])
    p_month = PredictPipeline().predict_one(base)["probability"]
    base["Contract"] = "Two year"
    p_two = PredictPipeline().predict_one(base)["probability"]
    assert p_two < p_month


def test_validation_errors():
    bad = dict(SAMPLE_CUSTOMERS["low"]["values"])
    bad["Contract"] = "Lifetime"
    with pytest.raises(ValidationError, match="Contract"):
        CustomData.from_dict(bad)
    bad = dict(SAMPLE_CUSTOMERS["low"]["values"])
    bad.pop("tenure")
    with pytest.raises(ValidationError, match="tenure"):
        CustomData.from_dict(bad)
    bad = dict(SAMPLE_CUSTOMERS["low"]["values"], MonthlyCharges="-5")
    with pytest.raises(ValidationError, match="negative"):
        CustomData.from_dict(bad)


def test_bands():
    assert risk_band(0.7) == "High" and risk_band(0.4) == "Medium" and risk_band(0.1) == "Low"
    assert tenure_band(0) == "0-6" and tenure_band(12) == "7-12" and tenure_band(72) == "49+"


def test_committed_model_meets_quality_bar():
    import json

    metrics = json.loads(METRICS_PATH.read_text())
    assert metrics["best_metrics"]["roc_auc"] >= 0.83
