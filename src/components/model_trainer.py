import json
import sys
from dataclasses import dataclass

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import METRICS_PATH, MODEL_PATH
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


def default_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            eval_metric="logloss", random_state=42,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.03, num_leaves=15, random_state=42, verbose=-1
        ),
        "CatBoost": CatBoostClassifier(
            verbose=0, random_state=42, allow_writing_files=False
        ),
    }


def evaluate(model, x_test, y_test) -> dict:
    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    }


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = str(MODEL_PATH)
    metrics_file_path: str = str(METRICS_PATH)
    # ROC-AUC is used to pick the winner: only ~26% of customers churn, so accuracy
    # alone rewards models that predict "stays" for everyone.
    selection_metric: str = "roc_auc"


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig | None = None, models: dict | None = None):
        self.model_trainer_config = config or ModelTrainerConfig()
        self.models = models if models is not None else default_models()

    def initiate_model_trainer(self, train_array, test_array) -> dict:
        try:
            x_train, y_train = train_array[:, :-1], train_array[:, -1].astype(int)
            x_test, y_test = test_array[:, :-1], test_array[:, -1].astype(int)

            metric = self.model_trainer_config.selection_metric
            results = {}
            fitted = {}
            for name, model in self.models.items():
                logging.info("Training %s", name)
                model.fit(x_train, y_train)
                results[name] = evaluate(model, x_test, y_test)
                fitted[name] = model
                print(f"{name:<20} " + "  ".join(f"{k}={v:.3f}" for k, v in results[name].items()))

            best_name = max(results, key=lambda n: results[n][metric])
            best_model = fitted[best_name]
            pred = best_model.predict(x_test)
            tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

            summary = {
                "best_model": best_name,
                "selection_metric": metric,
                "best_metrics": results[best_name],
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                "test_rows": int(len(y_test)),
                "churn_rate_test": round(float(y_test.mean()), 4),
                "models": results,
            }

            save_object(self.model_trainer_config.trained_model_file_path, best_model)
            with open(self.model_trainer_config.metrics_file_path, "w") as f:
                json.dump(summary, f, indent=2)

            print(f"\nBest model: {best_name}  ({metric}={results[best_name][metric]:.4f})")
            logging.info("Best Model Saved: %s", best_name)
            return summary
        except Exception as e:
            raise CustomException(e, sys) from e
