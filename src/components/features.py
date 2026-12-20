"""Domain features added before preprocessing (part of the saved preprocessor pipeline)."""

import numpy as np
import pandas as pd

ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
STREAMING = ["StreamingTV", "StreamingMovies"]

ENGINEERED_NUMERIC = ["addon_services", "streaming_services", "avg_monthly_spend", "charge_increase"]
ENGINEERED_CATEGORICAL = ["auto_pay", "new_customer"]

LABELS = {
    "addon_services": "Protection/support add-ons",
    "streaming_services": "Streaming services",
    "avg_monthly_spend": "Average monthly spend",
    "charge_increase": "Bill above own average",
    "auto_pay": "Automatic payment",
    "new_customer": "New customer (≤ 6 months)",
}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features a retention analyst would look at.

    * addon_services / streaming_services: how many extra services the customer uses
      (more services = more reasons to stay).
    * avg_monthly_spend: TotalCharges / tenure, and charge_increase: today's bill minus
      that average (a recent price rise is a classic churn trigger).
    * auto_pay: card or bank-transfer autopay; new_customer: tenure of 6 months or less.
    """
    out = df.copy()
    out["addon_services"] = (out[ADDONS] == "Yes").sum(axis=1)
    out["streaming_services"] = (out[STREAMING] == "Yes").sum(axis=1)
    tenure = pd.to_numeric(out["tenure"], errors="coerce").clip(lower=1)
    total = pd.to_numeric(out["TotalCharges"], errors="coerce")
    monthly = pd.to_numeric(out["MonthlyCharges"], errors="coerce")
    out["avg_monthly_spend"] = (total / tenure).fillna(monthly)
    out["charge_increase"] = monthly - out["avg_monthly_spend"]
    out["auto_pay"] = np.where(out["PaymentMethod"].astype(str).str.contains("automatic"), "Yes", "No")
    out["new_customer"] = np.where(pd.to_numeric(out["tenure"], errors="coerce") <= 6, "Yes", "No")
    return out
