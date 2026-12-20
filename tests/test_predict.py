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
    assert metrics["best_metrics"]["roc_auc"] >= 0.84
    assert metrics["best_metrics"]["recall"] >= 0.65  # tuned threshold catches most churners
    assert metrics["threshold"] < 0.5


def test_model_factors_explain_the_prediction():
    result = PredictPipeline().predict_one(SAMPLE_CUSTOMERS["high"]["values"])
    factors = result["model_factors"]
    assert 3 <= len(factors) <= 5
    assert factors == sorted(factors, key=lambda f: abs(f["effect"]), reverse=True)
    assert any(f["feature"] in {"Contract", "tenure", "InternetService"} and f["effect"] > 0 for f in factors)
    low = PredictPipeline().predict_one(SAMPLE_CUSTOMERS["low"]["values"])["model_factors"]
    assert sum(f["effect"] for f in low) < 0


def test_revenue_at_risk():
    from src.pipeline.predict_pipeline import revenue_at_risk

    assert revenue_at_risk(0.5, 100) == 600
    result = PredictPipeline().predict_one(SAMPLE_CUSTOMERS["high"]["values"])
    assert result["revenue_at_risk_12m"] == round(result["probability"] * 95.5 * 12, 2)


def test_batch_scoring_skips_bad_rows_and_sorts():
    import pandas as pd

    from src.config import ROOT

    df = pd.read_csv(ROOT / "data" / "sample_batch.csv")
    df.loc[2, "Contract"] = "Lifetime"
    scored, errors = PredictPipeline().predict_batch(df)
    assert len(scored) == len(df) - 1
    assert errors == ["Row 3: Contract must be one of: Month-to-month, One year, Two year"]
    assert scored["churn_probability"].is_monotonic_decreasing
    assert df.loc[2, "customerID"] not in set(scored["customerID"])
    assert {"risk_band", "revenue_at_risk_12m", "top_driver", "predicted_churn"} <= set(scored.columns)


def test_blank_total_charges_for_new_customer():
    values = dict(SAMPLE_CUSTOMERS["high"]["values"], tenure="0", TotalCharges=" ")
    assert CustomData.from_dict(values).fields["TotalCharges"] == 0.0
