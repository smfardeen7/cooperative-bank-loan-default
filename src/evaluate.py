from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.baseline_models import train_baselines
from src.data_loader import load_project_dataset
from src.model import LoanDefaultNet, ResidualLoanNet
from src.preprocessing import preprocess_data
from src.utils import configure_runtime, load_config, load_torch_checkpoint

configure_runtime()


def evaluate_model() -> pd.DataFrame:
    """Evaluate DL + sklearn baselines and write plots + a comparison table."""

    cfg = load_config()
    fig = Path(cfg["paths"]["figures"])
    fig.mkdir(parents=True, exist_ok=True)

    df = load_project_dataset(cfg)
    X_train, X_val, X_test, y_train, y_val, y_test, _y_train_pre_smote, _ = preprocess_data(
        df,
        cfg["data"]["test_size"],
        cfg["data"]["val_size"],
        cfg["data"]["random_seed"],
        cfg["paths"]["pipeline_save"],
        cfg["paths"]["scaler_save"],
    )

    base = train_baselines(np.vstack([X_train, X_val]), np.hstack([y_train, y_val]), X_test, y_test, fig)

    ck = load_torch_checkpoint(cfg["paths"]["model_save"], map_location="cpu")
    m = LoanDefaultNet(ck["n_features"]) if ck.get("architecture", "LoanDefaultNet") == "LoanDefaultNet" else ResidualLoanNet(ck["n_features"])
    m.load_state_dict(ck["state_dict"])
    m.eval()

    with torch.no_grad():
        pr = m(torch.tensor(X_test, dtype=torch.float32)).numpy().ravel()

    fpr, tpr, th = roc_curve(y_test, pr)
    opt = float(th[np.argmax(tpr - fpr)])
    yh = (pr >= opt).astype(int)
    roc = roc_auc_score(y_test, pr)
    P, R, _ = precision_recall_curve(y_test, pr)
    prauc = auc(R, P)

    plt.figure()
    plt.plot(fpr, tpr)
    plt.savefig(fig / "dl_roc_curve.png", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(R, P)
    plt.savefig(fig / "dl_pr_curve.png", dpi=300)
    plt.close()

    cm = confusion_matrix(y_test, yh)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.savefig(fig / "dl_confusion_matrix.png", dpi=300)
    plt.close()

    ts = np.linspace(0, 1, 101)
    ps: list[float] = []
    rs: list[float] = []
    fs: list[float] = []
    for t in ts:
        y = (pr >= t).astype(int)
        ps.append(float(precision_score(y_test, y, zero_division=0)))
        rs.append(float(recall_score(y_test, y, zero_division=0)))
        fs.append(float(f1_score(y_test, y, zero_division=0)))

    plt.figure()
    plt.plot(ts, ps, label="precision")
    plt.plot(ts, rs, label="recall")
    plt.plot(ts, fs, label="f1")
    plt.legend()
    plt.savefig(fig / "threshold_analysis.png", dpi=300)
    plt.close()

    rep = classification_report(y_test, yh, output_dict=True)
    spec = cm[0, 0] / max(cm[0, 0] + cm[0, 1], 1)
    sens = cm[1, 1] / max(cm[1, 1] + cm[1, 0], 1)

    dl = pd.DataFrame(
        [
            {
                "model": "Deep Learning",
                "auc_roc": roc,
                "precision": rep["1"]["precision"],
                "recall": rep["1"]["recall"],
                "f1": rep["1"]["f1-score"],
                "accuracy": rep["accuracy"],
                "auc_pr": prauc,
                "specificity": spec,
                "sensitivity": sens,
                "optimal_threshold": opt,
            }
        ]
    )

    out = pd.concat([base, dl], ignore_index=True, sort=False)
    out.to_csv(fig / "model_comparison.csv", index=False)
    return out


if __name__ == "__main__":
    print(evaluate_model())
