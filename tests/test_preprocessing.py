from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data_generator import generate_synthetic_data
from src.preprocessing import preprocess_data


def test_preprocessing_shapes_and_smote(tmp_path: Path) -> None:
    df = generate_synthetic_data(2000)
    df.loc[0, "monthly_income"] = np.nan

    X_train, X_val, X_test, y_train, y_val, y_test, _y_pre, _ = preprocess_data(
        df,
        0.15,
        0.15,
        42,
        tmp_path / "pre.joblib",
        tmp_path / "scaler.joblib",
    )

    assert X_train.shape[0] == y_train.shape[0]
    assert X_val.shape[0] == y_val.shape[0]
    assert X_test.shape[0] == y_test.shape[0]
    assert (y_train == 1).sum() == (y_train == 0).sum()
    assert np.isfinite(X_train).all()
