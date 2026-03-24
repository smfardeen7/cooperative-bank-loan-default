from __future__ import annotations

from pathlib import Path
from typing import Dict

import joblib
import torch

from src.model import LoanDefaultNet, ResidualLoanNet
from src.preprocessing import transform_single_input
from src.utils import configure_runtime, load_config, load_torch_checkpoint

configure_runtime()


def predict_single(raw_input: Dict[str, object]) -> float:
    """Return predicted default probability for a single raw borrower dict."""

    cfg = load_config()
    pre = joblib.load(Path(cfg["paths"]["pipeline_save"]))
    ck = load_torch_checkpoint(Path(cfg["paths"]["model_save"]), map_location="cpu")
    m = LoanDefaultNet(ck["n_features"]) if ck.get("architecture", "LoanDefaultNet") == "LoanDefaultNet" else ResidualLoanNet(ck["n_features"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    x = transform_single_input(raw_input, pre)
    with torch.no_grad():
        return float(m(torch.tensor(x, dtype=torch.float32)).numpy().ravel()[0])
