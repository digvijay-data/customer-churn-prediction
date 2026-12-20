import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.components.model_trainer import ModelTrainer, ModelTrainerConfig


def _toy_arrays(seed=0, n=400):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return np.c_[x, y]


def test_trainer_picks_best_and_writes_metrics(tmp_path):
    cfg = ModelTrainerConfig(
        trained_model_file_path=str(tmp_path / "model.pkl"),
        metrics_file_path=str(tmp_path / "metrics.json"),
    )
    models = {
        "Logistic Regression": LogisticRegression(),
        "Stump": DecisionTreeClassifier(max_depth=1),
    }
    summary = ModelTrainer(cfg, models).initiate_model_trainer(_toy_arrays(0), _toy_arrays(1))
    assert summary["best_model"] == "Logistic Regression"
    assert summary["best_metrics"]["roc_auc"] > 0.9
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert set(saved["models"]) == {"Logistic Regression", "Stump"}
    cm = saved["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 400
