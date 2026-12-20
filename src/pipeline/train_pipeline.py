"""Run the full training pipeline: ingest -> transform -> train/compare -> save.

Usage:  python -m src.pipeline.train_pipeline
"""

import json

import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.config import CATEGORICAL_COLUMNS, SEGMENTS_PATH, TARGET


def segment_churn_rates(train_df: pd.DataFrame) -> dict:
    """Churn rate of every category value in the training data.

    Used by the app to explain a prediction ("Month-to-month customers churn 43% of
    the time vs 27% overall") without depending on which model won.
    """
    overall = float(train_df[TARGET].mean())
    rates = {"overall": round(overall, 4), "features": {}}
    for col in CATEGORICAL_COLUMNS:
        grp = train_df.groupby(col)[TARGET].agg(["mean", "count"])
        rates["features"][col] = {
            str(k): {"rate": round(float(v["mean"]), 4), "count": int(v["count"])}
            for k, v in grp.iterrows()
        }
    tenure_band = pd.cut(train_df["tenure"], [-1, 6, 12, 24, 48, 100],
                         labels=["0-6", "7-12", "13-24", "25-48", "49+"])
    grp = train_df.groupby(tenure_band, observed=True)[TARGET].agg(["mean", "count"])
    rates["features"]["tenure_band"] = {
        str(k): {"rate": round(float(v["mean"]), 4), "count": int(v["count"])}
        for k, v in grp.iterrows()
    }
    return rates


def run_training() -> dict:
    train_path, test_path = DataIngestion().initiate_data_ingestion()
    train_arr, test_arr, _ = DataTransformation().initiate_data_transformation(train_path, test_path)
    summary = ModelTrainer().initiate_model_trainer(train_arr, test_arr)
    with open(SEGMENTS_PATH, "w") as f:
        json.dump(segment_churn_rates(pd.read_csv(train_path)), f, indent=2)
    return summary


if __name__ == "__main__":
    run_training()
