import json
import sys
from functools import lru_cache

import pandas as pd

from src.config import (
    ALLOWED_VALUES,
    FEATURE_COLUMNS,
    MODEL_PATH,
    NUMERICAL_COLUMNS,
    PREPROCESSOR_PATH,
    SEGMENTS_PATH,
)
from src.exception import CustomException
from src.utils import load_object

# What a retention team can actually do about each risk driver.
RETENTION_ACTIONS = {
    ("Contract", "Month-to-month"): "Offer a discounted 1-year or 2-year contract upgrade.",
    ("InternetService", "Fiber optic"): "Check fibre service quality and price versus competitors in the area.",
    ("PaymentMethod", "Electronic check"): "Nudge to autopay (card or bank transfer) with a small bill credit.",
    ("OnlineSecurity", "No"): "Bundle Online Security free for 3 months.",
    ("TechSupport", "No"): "Offer a free Tech Support trial and a proactive check-in call.",
    ("OnlineBackup", "No"): "Bundle Online Backup into the current plan.",
    ("DeviceProtection", "No"): "Offer Device Protection at a loyalty price.",
    ("PaperlessBilling", "Yes"): "Send a clear monthly bill summary to avoid bill shock.",
    ("SeniorCitizen", "1"): "Route to the senior-care support line with simpler plans.",
    ("Partner", "No"): "Promote family or multi-line plans.",
    ("Dependents", "No"): "Promote family or multi-line plans.",
    ("tenure_band", "0-6"): "Enrol in the first-90-days onboarding programme.",
    ("tenure_band", "7-12"): "Send a 1-year loyalty reward before the anniversary.",
}


class ValidationError(ValueError):
    """Raised when customer input is missing or has an invalid value."""


@lru_cache(maxsize=1)
def _load_artifacts():
    return load_object(PREPROCESSOR_PATH), load_object(MODEL_PATH)


@lru_cache(maxsize=1)
def _load_segments() -> dict:
    try:
        with open(SEGMENTS_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return {"overall": None, "features": {}}


def risk_band(probability: float) -> str:
    if probability >= 0.6:
        return "High"
    if probability >= 0.3:
        return "Medium"
    return "Low"


def tenure_band(tenure: float) -> str:
    for upper, label in [(6, "0-6"), (12, "7-12"), (24, "13-24"), (48, "25-48")]:
        if tenure <= upper:
            return label
    return "49+"


def explain(customer: dict, top_n: int = 4) -> list[dict]:
    """Return the customer's attributes whose segments churn far more than average.

    Rates come from the training data (artifacts/segment_churn_rates.json), so the
    explanation is the same whichever model won.
    """
    seg = _load_segments()
    overall = seg.get("overall")
    if not overall:
        return []
    values = {k: str(v) for k, v in customer.items() if k not in NUMERICAL_COLUMNS}
    values["tenure_band"] = tenure_band(float(customer["tenure"]))
    drivers = []
    for feature, value in values.items():
        info = seg["features"].get(feature, {}).get(value)
        if not info or info["count"] < 50:
            continue
        lift = info["rate"] / overall
        if lift >= 1.25:
            drivers.append({
                "feature": feature,
                "value": value,
                "segment_churn_rate": info["rate"],
                "overall_churn_rate": overall,
                "lift": round(lift, 2),
                "action": RETENTION_ACTIONS.get((feature, value)),
            })
    drivers.sort(key=lambda d: d["lift"], reverse=True)
    return drivers[:top_n]


class PredictPipeline:
    def predict(self, features: pd.DataFrame):
        try:
            preprocessor, model = _load_artifacts()
            data_scaled = preprocessor.transform(features)
            return model.predict(data_scaled), model.predict_proba(data_scaled)
        except Exception as e:
            raise CustomException(e, sys) from e

    def predict_one(self, customer: dict) -> dict:
        """Validate one customer, predict, and explain."""
        data = CustomData.from_dict(customer)
        df = data.get_data_as_dataframe()
        prediction, probability = self.predict(df)
        p = float(probability[0][1])
        return {
            "churn": bool(prediction[0]),
            "probability": round(p, 4),
            "risk_band": risk_band(p),
            "drivers": explain(df.iloc[0].to_dict()),
        }


class CustomData:
    def __init__(self, **fields):
        self.fields = fields

    @classmethod
    def from_dict(cls, raw: dict) -> "CustomData":
        missing = [c for c in FEATURE_COLUMNS if raw.get(c) in (None, "")]
        if missing:
            raise ValidationError(f"Missing fields: {', '.join(missing)}")
        clean = {}
        for col in FEATURE_COLUMNS:
            value = raw[col]
            if col in NUMERICAL_COLUMNS:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    raise ValidationError(f"{col} must be a number") from None
                if value < 0:
                    raise ValidationError(f"{col} cannot be negative")
            elif col == "SeniorCitizen":
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    raise ValidationError("SeniorCitizen must be 0 or 1") from None
            if col in ALLOWED_VALUES and value not in ALLOWED_VALUES[col]:
                raise ValidationError(
                    f"{col} must be one of: {', '.join(map(str, ALLOWED_VALUES[col]))}"
                )
            clean[col] = value
        return cls(**clean)

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            return pd.DataFrame({k: [v] for k, v in self.fields.items()})
        except Exception as e:
            raise CustomException(e, sys) from e
