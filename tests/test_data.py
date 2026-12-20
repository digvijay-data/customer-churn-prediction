import numpy as np
import pandas as pd

from src.components.data_ingestion import DataIngestion, DataIngestionConfig, clean_raw_data
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.config import DATA_PATH


def test_clean_raw_data_handles_blank_total_charges():
    df = pd.DataFrame({"TotalCharges": ["29.85", " ", "100"], "Churn": ["Yes", "No", "No"]})
    out = clean_raw_data(df)
    assert out["TotalCharges"].isna().sum() == 1
    assert out["TotalCharges"].iloc[0] == 29.85
    assert out["Churn"].tolist() == [1, 0, 0]


def test_dataset_shape_and_churn_rate():
    df = clean_raw_data(pd.read_csv(DATA_PATH))
    assert len(df) == 7043
    assert df["TotalCharges"].isna().sum() == 11  # the tenure-0 customers
    assert 0.26 < df["Churn"].mean() < 0.27


def test_ingestion_and_transformation(tmp_path):
    cfg = DataIngestionConfig(
        train_data_path=str(tmp_path / "train.csv"),
        test_data_path=str(tmp_path / "test.csv"),
        raw_data_path=str(tmp_path / "data.csv"),
    )
    train_path, test_path = DataIngestion(cfg).initiate_data_ingestion()
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    assert len(train) + len(test) == 7043
    # stratified split keeps the churn rate within half a point
    assert abs(train["Churn"].mean() - test["Churn"].mean()) < 0.005

    tcfg = DataTransformationConfig(preprocessor_obj_file_path=str(tmp_path / "pre.pkl"))
    train_arr, test_arr, pre_path = DataTransformation(tcfg).initiate_data_transformation(
        train_path, test_path
    )
    assert train_arr.shape[1] == test_arr.shape[1]
    assert not np.isnan(train_arr.astype(float)).any()
    assert (tmp_path / "pre.pkl").exists()
