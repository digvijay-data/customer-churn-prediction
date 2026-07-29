import os
import sys
from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join(
        "artifacts",
        "model.pkl"
    )


class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):

        try:

            logging.info("Splitting training and testing arrays")

            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            models = {

                "Logistic Regression": LogisticRegression(max_iter=1000),

                "Decision Tree": DecisionTreeClassifier(random_state=42),

                "Random Forest": RandomForestClassifier(random_state=42),

                "Gradient Boosting": GradientBoostingClassifier(random_state=42),

                "AdaBoost": AdaBoostClassifier(random_state=42),

                "XGBoost": XGBClassifier(
                    use_label_encoder=False,
                    eval_metric="logloss",
                    random_state=42
                ),

                "CatBoost": CatBoostClassifier(
                    verbose=0,
                    random_state=42
                )

            }

            best_model = None
            best_score = 0
            best_model_name = ""

            logging.info("Training Started")

            for name, model in models.items():

                model.fit(X_train, y_train)

                predictions = model.predict(X_test)

                score = accuracy_score(y_test, predictions)

                print(f"{name}: {score:.4f}")

                if score > best_score:
                    best_score = score
                    best_model = model
                    best_model_name = name

            print("\n==========================")
            print("Best Model :", best_model_name)
            print("Accuracy   :", round(best_score, 4))
            print("==========================")

            save_object(
                self.model_trainer_config.trained_model_file_path,
                best_model
            )

            logging.info("Best Model Saved")

            return best_score

        except Exception as e:
            raise CustomException(e, sys)