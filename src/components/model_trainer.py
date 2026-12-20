"""Train, tune and compare models; choose the winner and its decision threshold
using cross-validation on the training set only, then report once on the test set."""

import json
import sys
from dataclasses import dataclass

import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import METRICS_PATH, MODEL_PATH
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

SEED = 42


def default_search_space() -> dict:
    """model name -> (estimator, hyper-parameter distributions or None for 'use as is')."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000),
            {"C": loguniform(0.01, 10), "class_weight": [None, "balanced"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": randint(3, 10), "min_samples_leaf": randint(5, 80)},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
            {"max_depth": randint(4, 14), "min_samples_leaf": randint(2, 30), "max_features": ["sqrt", 0.3, 0.5]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"n_estimators": randint(100, 400), "learning_rate": loguniform(0.02, 0.2), "max_depth": randint(2, 5),
             "subsample": uniform(0.7, 0.3)},
        ),
        "AdaBoost": (
            AdaBoostClassifier(random_state=SEED),
            {"n_estimators": randint(50, 400), "learning_rate": loguniform(0.05, 1.0)},
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1),
            {"n_estimators": randint(150, 500), "max_depth": randint(2, 6), "learning_rate": loguniform(0.01, 0.2),
             "subsample": uniform(0.7, 0.3), "colsample_bytree": uniform(0.6, 0.4), "min_child_weight": randint(1, 10)},
        ),
        "LightGBM": (
            LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=-1),
            {"n_estimators": randint(150, 600), "num_leaves": randint(7, 40), "learning_rate": loguniform(0.01, 0.1),
             "min_child_samples": randint(10, 80), "subsample": uniform(0.7, 0.3), "subsample_freq": [1],
             "colsample_bytree": uniform(0.6, 0.4), "reg_lambda": loguniform(0.01, 10)},
        ),
        "CatBoost": (
            CatBoostClassifier(verbose=0, random_state=SEED, allow_writing_files=False, iterations=400),
            {"depth": randint(3, 7), "learning_rate": loguniform(0.02, 0.15), "l2_leaf_reg": loguniform(1, 10)},
        ),
    }


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
    }


def best_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 on out-of-fold predictions (never on the test set)."""
    grid = np.round(np.arange(0.15, 0.71, 0.01), 2)
    scores = [f1_score(y_true, (proba >= t).astype(int)) for t in grid]
    return round(float(grid[int(np.argmax(scores))]), 2)


def capture_at(y_true, proba, share: float) -> float:
    """Share of all churners found by contacting the riskiest `share` of customers."""
    n = max(1, int(round(len(proba) * share)))
    top = np.argsort(-proba)[:n]
    return round(float(np.asarray(y_true)[top].sum() / np.asarray(y_true).sum()), 4)


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = str(MODEL_PATH)
    metrics_file_path: str = str(METRICS_PATH)
    n_iter: int = 15
    cv_folds: int = 5


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig | None = None, search_space: dict | None = None):
        self.model_trainer_config = config or ModelTrainerConfig()
        self.search_space = search_space if search_space is not None else default_search_space()

    def initiate_model_trainer(self, train_array, test_array) -> dict:
        try:
            cfg = self.model_trainer_config
            x_train, y_train = train_array[:, :-1].astype(float), train_array[:, -1].astype(int)
            x_test, y_test = test_array[:, :-1].astype(float), test_array[:, -1].astype(int)
            cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=SEED)

            results, tuned = {}, {}
            for name, (estimator, params) in self.search_space.items():
                logging.info("Tuning %s", name)
                if params:
                    search = RandomizedSearchCV(estimator, params, n_iter=cfg.n_iter, scoring="roc_auc", cv=cv,
                                                random_state=SEED, n_jobs=1, refit=True)
                    search.fit(x_train, y_train)
                    model, cv_auc, best_params = search.best_estimator_, search.best_score_, search.best_params_
                else:
                    oof = cross_val_predict(estimator, x_train, y_train, cv=cv, method="predict_proba")[:, 1]
                    model, cv_auc, best_params = estimator.fit(x_train, y_train), roc_auc_score(y_train, oof), {}
                tuned[name] = model
                test_proba = model.predict_proba(x_test)[:, 1]
                results[name] = {"cv_roc_auc": round(float(cv_auc), 4), **metrics_at(y_test, test_proba, 0.5),
                                 "params": {k: (round(v, 4) if isinstance(v, float) else v)
                                            for k, v in best_params.items()}}
                print(f"{name:<20} CV AUC {cv_auc:.4f} | test AUC {results[name]['roc_auc']:.4f}")

            # Winner chosen on cross-validation, so the test set stays an honest final check.
            best_name = max(results, key=lambda n: results[n]["cv_roc_auc"])
            best_model = tuned[best_name]

            oof = cross_val_predict(best_model, x_train, y_train, cv=cv, method="predict_proba")[:, 1]
            threshold = best_threshold(y_train, oof)
            proba = best_model.predict_proba(x_test)[:, 1]
            pred = (proba >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

            summary = {
                "best_model": best_name,
                "selection": "highest 5-fold cross-validated ROC-AUC on the training set",
                "threshold": threshold,
                "best_metrics": metrics_at(y_test, proba, threshold),
                "metrics_at_0_5": metrics_at(y_test, proba, 0.5),
                "brier_score": round(float(brier_score_loss(y_test, proba)), 4),
                "capture_top_20pct": capture_at(y_test, proba, 0.2),
                "capture_top_40pct": capture_at(y_test, proba, 0.4),
                "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                "test_rows": int(len(y_test)),
                "churn_rate_test": round(float(y_test.mean()), 4),
                "models": results,
            }
            save_object(cfg.trained_model_file_path, best_model)
            with open(cfg.metrics_file_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"\nBest model: {best_name} (CV AUC {results[best_name]['cv_roc_auc']:.4f}), "
                  f"threshold {threshold}, test: {summary['best_metrics']}")
            return summary
        except Exception as e:
            raise CustomException(e, sys) from e
