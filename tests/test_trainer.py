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
    space = {
        "Logistic Regression": (LogisticRegression(), {"C": [0.1, 1.0]}),
        "Stump": (DecisionTreeClassifier(max_depth=1), None),
    }
    cfg.n_iter, cfg.cv_folds = 2, 3
    summary = ModelTrainer(cfg, space).initiate_model_trainer(_toy_arrays(0), _toy_arrays(1))
    assert summary["best_model"] == "Logistic Regression"
    assert summary["best_metrics"]["roc_auc"] > 0.9
    assert 0.15 <= summary["threshold"] <= 0.7
    assert saved_keys_ok(summary)
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert set(saved["models"]) == {"Logistic Regression", "Stump"}
    cm = saved["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == 400


def saved_keys_ok(summary):
    return {"cv_roc_auc", "params"} <= set(summary["models"]["Logistic Regression"]) and "capture_top_20pct" in summary


def test_best_threshold_and_capture():
    from src.components.model_trainer import best_threshold, capture_at

    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.9])
    assert 0.36 <= best_threshold(y, p) <= 0.4
    assert capture_at(y, p, 1 / 3) == 1.0
