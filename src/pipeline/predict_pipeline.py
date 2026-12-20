import json
import sys
from functools import lru_cache

import pandas as pd

from src.components.features import add_features
from src.config import (
    ALLOWED_VALUES,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    NUMERICAL_COLUMNS,
    PREPROCESSOR_PATH,
    SEGMENTS_PATH,
)
from src.exception import CustomException
from src.pipeline.explain import DISPLAY, explain_customer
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


@lru_cache(maxsize=1)
def _load_metrics() -> dict:
    try:
        with open(METRICS_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def decision_threshold() -> float:
    return float(_load_metrics().get("threshold", 0.5))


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


def revenue_at_risk(probability: float, monthly_charges: float, months: int = 12) -> float:
    """Expected revenue lost over the next `months` if nothing is done."""
    return round(probability * monthly_charges * months, 2)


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


def driver_label(driver: dict) -> str:
    """'tenure_band'/'0-6' -> 'Tenure 0-6 months'; 'PaymentMethod'/'Electronic check' -> 'Payment method: ...'."""
    feature, value = driver["feature"], driver["value"]
    if feature == "tenure_band":
        return f"Tenure {value} months"
    if feature == "SeniorCitizen":
        return "Senior citizen"
    return f"{DISPLAY.get(feature, feature)}: {value}"


class PredictPipeline:
    def predict(self, features: pd.DataFrame):
        """(labels at the tuned threshold, class probabilities)."""
        try:
            preprocessor, model = _load_artifacts()
            proba = model.predict_proba(preprocessor.transform(features))
            return (proba[:, 1] >= decision_threshold()).astype(int), proba
        except Exception as e:
            raise CustomException(e, sys) from e

    def predict_one(self, customer: dict) -> dict:
        """Validate one customer, predict, and explain."""
        df = CustomData.from_dict(customer).get_data_as_dataframe()
        prediction, probability = self.predict(df)
        p = float(probability[0][1])
        preprocessor, model = _load_artifacts()
        raw = add_features(df).iloc[0].to_dict()
        return {
            "churn": bool(prediction[0]),
            "probability": round(p, 4),
            "risk_band": risk_band(p),
            "threshold": decision_threshold(),
            "revenue_at_risk_12m": revenue_at_risk(p, float(df["MonthlyCharges"].iloc[0])),
            "model_factors": explain_customer(preprocessor, model, df, raw),
            "drivers": explain(df.iloc[0].to_dict()),
        }

    def predict_batch(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """Score many customers. Invalid rows are skipped and reported, not fatal."""
        rows, ids, errors = [], [], []
        for i, record in enumerate(df.to_dict(orient="records"), start=1):
            try:
                rows.append(CustomData.from_dict(record).fields)
                ids.append(record.get("customerID", f"row-{i}"))
            except ValidationError as e:
                errors.append(f"Row {i}: {e}")
        if not rows:
            return pd.DataFrame(), errors
        clean = pd.DataFrame(rows)[FEATURE_COLUMNS]
        _, proba = self.predict(clean)
        p = proba[:, 1]
        out = clean.copy()
        out.insert(0, "customerID", ids)
        out["churn_probability"] = p.round(4)
        out["risk_band"] = [risk_band(x) for x in p]
        out["predicted_churn"] = p >= decision_threshold()
        out["revenue_at_risk_12m"] = (p * out["MonthlyCharges"] * 12).round(2)
        out["top_driver"] = [
            (lambda d: driver_label(d[0]) if d else "-")(explain(r)) for r in rows
        ]
        return out.sort_values("churn_probability", ascending=False).reset_index(drop=True), errors


class CustomData:
    def __init__(self, **fields):
        self.fields = fields

    @classmethod
    def from_dict(cls, raw: dict) -> "CustomData":
        raw = dict(raw)
        total = raw.get("TotalCharges")
        if total is None or (isinstance(total, float) and total != total) or str(total).strip() == "":
            # brand-new customers (tenure 0) have no TotalCharges yet in the source data
            try:
                raw["TotalCharges"] = float(raw.get("tenure")) * float(raw.get("MonthlyCharges"))
            except (TypeError, ValueError):
                pass
        missing = [c for c in FEATURE_COLUMNS if raw.get(c) is None or str(raw.get(c)).strip() in ("", "nan")]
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
