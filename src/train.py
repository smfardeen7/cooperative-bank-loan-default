from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data_loader import load_project_dataset
from src.model import LoanDataset, LoanDefaultNet, ResidualLoanNet
from src.preprocessing import preprocess_data
from src.training_utils import EarlyStopping
from src.utils import configure_runtime, load_config, set_seeds

configure_runtime()


def _weighted_bce(pred: torch.Tensor, target: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy with per-positive weighting (works without logits)."""

    w = torch.where(target > 0.5, pos_weight, torch.ones_like(pos_weight))
    eps = 1e-7
    p = pred.clamp(eps, 1 - eps)
    loss = -(w * (target * torch.log(p) + (1 - target) * torch.log(1 - p))).mean()
    return loss


def train_model() -> dict[str, list[float]]:
    """Train the neural baseline with BCE + class imbalance weighting."""

    cfg = load_config()
    set_seeds(int(cfg["data"]["random_seed"]))

    df = load_project_dataset(cfg)
    processed = Path(cfg["data"]["processed_path"]) / "model_input_dataset.csv"
    processed.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed, index=False)

    # Persist preprocessing artifacts for inference/explainability.
    X_train, X_val, _X_test, y_train, y_val, _y_test, y_train_orig, _pre = preprocess_data(
        df,
        float(cfg["data"]["test_size"]),
        float(cfg["data"]["val_size"]),
        int(cfg["data"]["random_seed"]),
        cfg["paths"]["pipeline_save"],
        cfg["paths"]["scaler_save"],
    )

    # pos_weight should reflect the *original* training imbalance (pre-SMOTE).
    pos = float((y_train_orig == 1).sum())
    neg = float((y_train_orig == 0).sum())
    pos_weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos_weight = pos_weight.to(device)

    model = (
        LoanDefaultNet(X_train.shape[1]) if cfg["model"]["architecture"] == "LoanDefaultNet" else ResidualLoanNet(X_train.shape[1])
    ).to(device)

    tr = DataLoader(LoanDataset(X_train, y_train), batch_size=int(cfg["model"]["batch_size"]), shuffle=True)
    va = DataLoader(LoanDataset(X_val, y_val), batch_size=int(cfg["model"]["batch_size"]))

    opt = Adam(model.parameters(), lr=float(cfg["model"]["learning_rate"]), weight_decay=float(cfg["model"]["weight_decay"]))
    sch = ReduceLROnPlateau(
        opt,
        mode="min",
        patience=int(cfg["model"]["lr_scheduler_patience"]),
        factor=float(cfg["model"]["lr_scheduler_factor"]),
    )
    def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return _weighted_bce(pred, target, pos_weight)

    stopper = EarlyStopping(patience=int(cfg["model"]["early_stopping_patience"]))
    hist: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_auc": [], "lr": []}

    best_state = None
    best_val = float("inf")

    for epoch in range(int(cfg["model"]["max_epochs"])):
        model.train()
        tl: list[float] = []
        for xb, yb in tqdm(tr, leave=False, desc=f"epoch {epoch+1}"):
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)

            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(float(loss.item()))

        model.eval()
        vl: list[float] = []
        yt: list[float] = []
        yp: list[float] = []
        with torch.no_grad():
            for xb, yb in va:
                xb = xb.to(device)
                yb = yb.to(device)
                pred = model(xb)
                vl.append(float(loss_fn(pred, yb).item()))
                yt.extend(yb.detach().cpu().numpy().ravel().tolist())
                yp.extend(pred.detach().cpu().numpy().ravel().tolist())

        trl = float(np.mean(tl)) if tl else float("nan")
        vall = float(np.mean(vl)) if vl else float("nan")
        auc = float(roc_auc_score(yt, yp)) if len(set(yt)) > 1 else float("nan")

        sch.step(vall)
        hist["train_loss"].append(trl)
        hist["val_loss"].append(vall)
        hist["val_auc"].append(auc)
        hist["lr"].append(float(opt.param_groups[0]["lr"]))

        print(f"epoch={epoch+1:03d} train_loss={trl:.4f} val_loss={vall:.4f} val_auc={auc:.4f} lr={hist['lr'][-1]:.2e}")

        if vall < best_val:
            best_val = vall
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if stopper.step(vall):
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    mp = Path(cfg["paths"]["model_save"])
    mp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "n_features": int(X_train.shape[1]), "architecture": cfg["model"]["architecture"]}, mp)

    # Small background set for SHAP in the Streamlit app (deterministic subsample).
    rng = np.random.default_rng(int(cfg["data"]["random_seed"]))
    n_bg = min(256, X_train.shape[0])
    bg_idx = rng.choice(X_train.shape[0], size=n_bg, replace=False)
    bg = X_train[bg_idx]
    shap_path = Path(cfg["paths"]["shap_background"])
    shap_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(shap_path, X_bg=bg.astype(np.float32))

    fig = Path(cfg["paths"]["figures"])
    fig.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.plot(hist["train_loss"], label="train")
    plt.plot(hist["val_loss"], label="val")
    plt.legend()
    plt.savefig(fig / "training_losses.png", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(hist["val_auc"])
    plt.savefig(fig / "validation_auc.png", dpi=300)
    plt.close()

    plt.figure()
    plt.plot(hist["lr"])
    plt.savefig(fig / "learning_rate_schedule.png", dpi=300)
    plt.close()

    return hist


if __name__ == "__main__":
    train_model()
