"""Per-customer explanations from the trained model itself (SHAP-style contributions).

Tree boosters (CatBoost, LightGBM, XGBoost) return exact TreeSHAP contributions in
log-odds; linear models use coefficient x value. One-hot columns are summed back to
the original feature, so "Contract_Month-to-month" and "Contract_Two year" become
one "Contract" factor.
"""

from __future__ import annotations

import numpy as np

from src.components.features import LABELS as ENGINEERED_LABELS
from src.config import CATEGORICAL_COLUMNS, NUMERICAL_COLUMNS

DISPLAY = {
    "tenure": "Tenure (months)", "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges",
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Partner", "Dependents": "Dependents",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines", "InternetService": "Internet service",
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract", "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
    **ENGINEERED_LABELS,
}


def _raw_contributions(model, x: np.ndarray) -> np.ndarray | None:
    name = type(model).__name__
    if name == "CatBoostClassifier":
        from catboost import Pool

        return model.get_feature_importance(Pool(x), type="ShapValues")[:, :-1]
    if name == "LGBMClassifier":
        return model.booster_.predict(x, pred_contrib=True)[:, :-1]
    if name == "XGBClassifier":
        from xgboost import DMatrix

        return model.get_booster().predict(DMatrix(x), pred_contribs=True)[:, :-1]
    if hasattr(model, "coef_"):
        return x * model.coef_[0]
    return None


def _original_name(transformed: str, originals: list[str]) -> str:
    base = transformed.split("__", 1)[-1]
    for col in sorted(originals, key=len, reverse=True):
        if base == col or base.startswith(col + "_"):
            return col
    return base


def explain_customer(preprocessor, model, row_df, raw_values: dict, top_n: int = 5) -> list[dict] | None:
    """Top factors for one customer, largest absolute effect first.

    `effect` is in log-odds: positive pushes towards churn, negative towards staying.
    """
    x = preprocessor.transform(row_df)
    contrib = _raw_contributions(model, np.asarray(x, dtype=float))
    if contrib is None:
        return None
    names = preprocessor.named_steps["columns"].get_feature_names_out()
    originals = NUMERICAL_COLUMNS + CATEGORICAL_COLUMNS + list(ENGINEERED_LABELS)
    totals: dict[str, float] = {}
    for name, value in zip(names, contrib[0], strict=True):
        key = _original_name(name, originals)
        totals[key] = totals.get(key, 0.0) + float(value)
    ordered = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    factors = []
    for feature, effect in ordered:
        value = raw_values.get(feature)
        if feature == "SeniorCitizen":
            value = "Yes" if str(value) == "1" else "No"
        if isinstance(value, float):
            value = int(value) if value.is_integer() else round(value, 1)
        factors.append({
            "feature": feature,
            "label": DISPLAY.get(feature, feature),
            "value": value,
            "effect": round(effect, 3),
            "direction": "raises risk" if effect > 0 else "lowers risk",
        })
    return factors
