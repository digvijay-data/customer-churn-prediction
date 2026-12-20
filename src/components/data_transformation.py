import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.components.features import ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, add_features
from src.config import (
    CATEGORICAL_COLUMNS,
    ID_COLUMN,
    NUMERICAL_COLUMNS,
    PREPROCESSOR_PATH,
    TARGET,
)
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = str(PREPROCESSOR_PATH)


class DataTransformation:
    def __init__(self, config: DataTransformationConfig | None = None):
        self.data_transformation_config = config or DataTransformationConfig()

    @staticmethod
    def get_data_transformer_object() -> Pipeline:
        num_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        columns = ColumnTransformer(
            transformers=[
                ("num_pipeline", num_pipeline, NUMERICAL_COLUMNS + ENGINEERED_NUMERIC),
                ("cat_pipeline", cat_pipeline, CATEGORICAL_COLUMNS + ENGINEERED_CATEGORICAL),
            ]
        )
        return Pipeline(steps=[
            ("features", FunctionTransformer(add_features)),
            ("columns", columns),
        ])

    def initiate_data_transformation(self, train_path, test_path):
        try:
            train_df = pd.read_csv(train_path).drop(columns=[ID_COLUMN], errors="ignore")
            test_df = pd.read_csv(test_path).drop(columns=[ID_COLUMN], errors="ignore")
            logging.info("Train and Test data loaded")

            preprocessing_obj = self.get_data_transformer_object()

            x_train = train_df.drop(columns=[TARGET])
            x_test = test_df.drop(columns=[TARGET])

            train_arr = np.c_[preprocessing_obj.fit_transform(x_train), train_df[TARGET].to_numpy()]
            test_arr = np.c_[preprocessing_obj.transform(x_test), test_df[TARGET].to_numpy()]

            save_object(self.data_transformation_config.preprocessor_obj_file_path, preprocessing_obj)
            logging.info("Preprocessor saved successfully")

            return train_arr, test_arr, self.data_transformation_config.preprocessor_obj_file_path
        except Exception as e:
            raise CustomException(e, sys) from e
