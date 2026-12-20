"""Draw the evaluation charts used in the README (run after training).

Usage:  python -m src.pipeline.train_pipeline && python scripts/make_charts.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, ID_COLUMN, METRICS_PATH, SEGMENTS_PATH, TARGET  # noqa: E402
from src.utils import load_object  # noqa: E402

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, GREY, RED = "#2f5bea", "#c5ccd8", "#d64545"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

metrics = json.loads(METRICS_PATH.read_text())
seg = json.loads(SEGMENTS_PATH.read_text())

# 1. Model comparison
models = pd.DataFrame(metrics["models"]).T.drop(columns=["params"]).astype(float).sort_values("cv_roc_auc")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, col, title in [(axes[0], "cv_roc_auc", "5-fold CV ROC-AUC (used to choose)"),
                       (axes[1], "roc_auc", "Test ROC-AUC (final check)")]:
    colours = [BLUE if n == metrics["best_model"] else GREY for n in models.index]
    ax.barh(models.index, models[col], color=colours)
    lo = models[col].min() - 0.03
    ax.set_xlim(lo, models[col].max() + 0.01)
    for i, v in enumerate(models[col]):
        ax.text(v + 0.001, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_title(title)
fig.suptitle("8 tuned models (randomised search, 15 settings each)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "model_comparison.png", dpi=150)
plt.close(fig)

# 2. ROC curve + confusion matrix for the chosen model
test = pd.read_csv(ARTIFACTS_DIR / "test.csv").drop(columns=[ID_COLUMN])
pre, model = load_object(ARTIFACTS_DIR / "preprocessor.pkl"), load_object(ARTIFACTS_DIR / "model.pkl")
x = pre.transform(test.drop(columns=[TARGET]))
y = test[TARGET]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
RocCurveDisplay.from_estimator(model, x, y, ax=axes[0], curve_kwargs={"color": BLUE}, name=metrics["best_model"])
axes[0].plot([0, 1], [0, 1], "--", color=GREY)
axes[0].set_title("ROC curve")
threshold = metrics["threshold"]
ConfusionMatrixDisplay.from_predictions(
    y, (model.predict_proba(x)[:, 1] >= threshold).astype(int), ax=axes[1],
    display_labels=["Stays", "Churns"], cmap="Blues", colorbar=False,
)
axes[1].set_title(f"Confusion matrix (tuned threshold {threshold})")
fig.tight_layout()
fig.savefig(OUT / "roc_confusion.png", dpi=150)
plt.close(fig)

# 3. Churn rate by segment (what drives churn)
rows = []
for feat, label in [("Contract", "Contract"), ("InternetService", "Internet"),
                    ("PaymentMethod", "Payment"), ("tenure_band", "Tenure (months)"),
                    ("TechSupport", "Tech support")]:
    for value, info in seg["features"][feat].items():
        rows.append((f"{label}: {value}", info["rate"]))
df = pd.DataFrame(rows, columns=["segment", "rate"]).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 6.2))
colours = [RED if r > seg["overall"] * 1.25 else GREY for r in df["rate"]]
ax.barh(df["segment"], df["rate"] * 100, color=colours)
ax.axvline(seg["overall"] * 100, color=BLUE, ls="--", lw=1)
ax.text(seg["overall"] * 100 + 0.5, -0.9, f"average {seg['overall']*100:.0f}%", color=BLUE)
ax.set_xlabel("Churn rate in training data (%)")
ax.set_title("Who churns? Segments in red churn 25%+ more than average")
fig.tight_layout()
fig.savefig(OUT / "churn_by_segment.png", dpi=150)
plt.close(fig)
print("Charts written to", OUT)
