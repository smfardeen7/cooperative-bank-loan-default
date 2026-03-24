from __future__ import annotations

from pathlib import Path

import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import LogisticRegression

from src.data_loader import load_project_dataset
from src.model import LoanDefaultNet, ResidualLoanNet
from src.preprocessing import preprocess_data
from src.utils import configure_runtime, load_config, load_torch_checkpoint

configure_runtime()


def run_explainability(max_samples: int = 500) -> pd.DataFrame:
    """Generate SHAP/LIME/PDP artifacts for the trained model."""

    cfg = load_config()
    fig = Path(cfg["paths"]["figures"])
    fig.mkdir(parents=True, exist_ok=True)

    df = load_project_dataset(cfg)
    X_train, _, X_test, y_train, _, _, _, _ = preprocess_data(
        df,
        cfg["data"]["test_size"],
        cfg["data"]["val_size"],
        cfg["data"]["random_seed"],
        cfg["paths"]["pipeline_save"],
        cfg["paths"]["scaler_save"],
    )

    ck = load_torch_checkpoint(cfg["paths"]["model_save"], map_location="cpu")
    m = LoanDefaultNet(ck["n_features"]) if ck.get("architecture", "LoanDefaultNet") == "LoanDefaultNet" else ResidualLoanNet(ck["n_features"])
    m.load_state_dict(ck["state_dict"])
    m.eval()

    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_test), size=min(max_samples, len(X_test)), replace=False)
    Xs = X_test[idx]

    def pred(a: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            q = m(torch.tensor(a, dtype=torch.float32)).numpy().ravel()
        return np.vstack([1 - q, q]).T

    ex = shap.KernelExplainer(lambda a: pred(a)[:, 1], X_train[:100])
    vals = ex.shap_values(Xs[:200], nsamples=100)
    fn = [f"f_{i}" for i in range(X_train.shape[1])]

    shap.summary_plot(vals, Xs[:200], feature_names=fn, show=False)
    plt.savefig(fig / "shap_summary_beeswarm.png", dpi=300)
    plt.close()

    shap.summary_plot(vals, Xs[:200], feature_names=fn, plot_type="bar", show=False)
    plt.savefig(fig / "shap_summary_bar.png", dpi=300)
    plt.close()

    imp = np.mean(np.abs(vals), axis=0)
    top = np.argsort(imp)[-10:][::-1]
    risk = pd.DataFrame({"feature": [fn[i] for i in top], "importance": imp[top]})
    risk.to_csv(fig / "top_risk_factors.csv", index=False)

    for i in top[:5]:
        shap.dependence_plot(i, vals, Xs[:200], feature_names=fn, show=False)
        plt.savefig(fig / f"shap_dependence_{fn[i]}.png", dpi=300)
        plt.close()

    wx = shap.Explanation(values=vals[0], base_values=ex.expected_value, data=Xs[0], feature_names=fn)
    shap.waterfall_plot(wx, show=False)
    plt.savefig(fig / "shap_waterfall_single.png", dpi=300)
    plt.close()

    lx = lime.lime_tabular.LimeTabularExplainer(X_train, feature_names=fn, class_names=["non_default", "default"], mode="classification")
    for i, n in zip([0, len(Xs) // 2, -1], ["default_like", "borderline", "safe_like"]):
        lx.explain_instance(Xs[i], pred, num_features=10).save_to_file(str(fig / f"lime_{n}.html"))

    lr = LogisticRegression(max_iter=500).fit(X_train, y_train)
    PartialDependenceDisplay.from_estimator(lr, X_train, features=list(top[:6]))
    plt.savefig(fig / "partial_dependence_top6.png", dpi=300)
    plt.close()

    return risk


if __name__ == "__main__":
    print(run_explainability())
