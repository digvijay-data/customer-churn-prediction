import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ARTIFACTS_DIR, DATA_PATH, TARGET
from src.exception import CustomException
from src.logger import logging


@dataclass
class DataIngestionConfig:
    source_path: str = str(DATA_PATH)
    train_data_path: str = str(ARTIFACTS_DIR / "train.csv")
    test_data_path: str = str(ARTIFACTS_DIR / "test.csv")
    raw_data_path: str = str(ARTIFACTS_DIR / "data.csv")
    test_size: float = 0.2
    random_state: int = 42


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the known quirks of the Telco dataset.

    * ``TotalCharges`` is stored as text and is blank (" ") for brand-new customers
      with tenure 0; it becomes numeric, and the blanks become NaN (imputed later).
    * ``Churn`` Yes/No becomes 1/0.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip().replace("", None), errors="coerce"
    )
    if not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    return df


class DataIngestion:
    def __init__(self, config: DataIngestionConfig | None = None):
        self.ingestion_config = config or DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method")
        try:
            cfg = self.ingestion_config
            df = clean_raw_data(pd.read_csv(cfg.source_path))
            logging.info("Dataset read successfully: %s rows", len(df))

            os.makedirs(os.path.dirname(cfg.train_data_path), exist_ok=True)
            df.to_csv(cfg.raw_data_path, index=False)

            # Stratify so train and test keep the same churn rate (~26.5%).
            train_set, test_set = train_test_split(
                df,
                test_size=cfg.test_size,
                random_state=cfg.random_state,
                stratify=df[TARGET],
            )
            train_set.to_csv(cfg.train_data_path, index=False)
            test_set.to_csv(cfg.test_data_path, index=False)
            logging.info("Data Ingestion Completed")
            return cfg.train_data_path, cfg.test_data_path
        except Exception as e:
            raise CustomException(e, sys) from e
