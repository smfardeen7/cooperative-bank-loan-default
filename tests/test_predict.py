from __future__ import annotations

from pathlib import Path

import torch

from src.data_generator import generate_synthetic_data
from src.model import LoanDefaultNet
from src.preprocessing import preprocess_data, transform_single_input


def test_single_prediction_deterministic(tmp_path: Path) -> None:
    df = generate_synthetic_data(1000)
    X_train, _, _, _, _, _, _, pre = preprocess_data(df, 0.15, 0.15, 42, tmp_path / "pre.joblib", tmp_path / "scaler.joblib")
    m = LoanDefaultNet(X_train.shape[1])
    m.eval()

    row = df.drop(columns=["default"]).iloc[0].to_dict()
    x = transform_single_input(row, pre)

    with torch.no_grad():
        p1 = m(torch.tensor(x, dtype=torch.float32)).numpy().ravel()[0]
        p2 = m(torch.tensor(x, dtype=torch.float32)).numpy().ravel()[0]

    assert abs(float(p1) - float(p2)) < 1e-12
    assert 0 <= p1 <= 1
