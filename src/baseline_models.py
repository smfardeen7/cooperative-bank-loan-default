from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from xgboost import XGBClassifier

from src.utils import configure_runtime

configure_runtime()


class LogisticRegressionSGD:
    """Stable logistic baseline wrapper with predict_proba interface."""

    def __init__(self) -> None:
        self.model = SGDClassifier(loss="log_loss", class_weight="balanced", max_iter=2000, tol=1e-3, random_state=42)

    def fit(self, x, y):
        self.model.fit(x, y)
        return self

    def predict_proba(self, x):
        z = self.model.decision_function(x)
        p1 = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        return np.vstack([1 - p1, p1]).T


def _eval(name: str, m, Xt, yt, fig: Path) -> dict[str, float]:
    """Train/test evaluation helper: metrics + ROC/CM plots."""

    yp = m.predict_proba(Xt)[:, 1]
    yh = (yp >= 0.5).astype(int)
    out = {
        "model": name,
        "auc_roc": roc_auc_score(yt, yp),
        "precision": precision_score(yt, yh, zero_division=0),
        "recall": recall_score(yt, yh, zero_division=0),
        "f1": f1_score(yt, yh, zero_division=0),
        "accuracy": accuracy_score(yt, yh),
    }

    fpr, tpr, _ = roc_curve(yt, yp)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], "k--")
    plt.title(f"ROC {name}")
    plt.savefig(fig / f'roc_{name.lower().replace(" ", "_")}.png', dpi=300)
    plt.close()

    cm = confusion_matrix(yt, yh)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title(f"CM {name}")
    plt.savefig(fig / f'cm_{name.lower().replace(" ", "_")}.png', dpi=300)
    plt.close()
    return out


def train_baselines(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, figures_dir: Path) -> pd.DataFrame:
    """Fit sklearn baselines and return a comparison table row per model."""
    X_train = np.nan_to_num(np.asarray(X_train, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
    X_test = np.nan_to_num(np.asarray(X_test, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
    X_train = np.clip(X_train, -1e4, 1e4)
    X_test = np.clip(X_test, -1e4, 1e4)
    figures_dir.mkdir(parents=True, exist_ok=True)
    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    models = {
        "Logistic Regression": LogisticRegressionSGD(),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42),
        "XGBoost": XGBClassifier(scale_pos_weight=float(spw), eval_metric="logloss", random_state=42),
    }
    rows = []
    for n, m in models.items():
        m.fit(X_train, y_train)
        rows.append(_eval(n, m, X_test, y_test, figures_dir))
    return pd.DataFrame(rows)
