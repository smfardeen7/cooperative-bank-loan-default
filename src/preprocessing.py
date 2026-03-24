from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.feature_engineering import engineer_features

ORDINAL_FEATURES = ["education"]
ORDINAL_CATEGORIES = [["Below Secondary", "Secondary", "Graduate", "Post-Graduate"]]
NOMINAL_FEATURES = [
    "employment_type",
    "employer_type",
    "loan_purpose",
    "residence_type",
    "gender",
    "marital_status",
    "guarantor",
    "is_existing_customer",
    "has_insurance",
]


def _extract_numeric_scaler(preprocessor: ColumnTransformer) -> StandardScaler:
    """Return the fitted `StandardScaler` used on numeric columns."""

    for name, trans, _cols in preprocessor.transformers_:
        if name != "num":
            continue
        if not isinstance(trans, Pipeline):
            raise TypeError("Expected numeric transformer to be a sklearn Pipeline.")
        for step_name, step in trans.steps:
            if isinstance(step, StandardScaler):
                return step
        raise RuntimeError("Could not find StandardScaler in numeric pipeline.")

    raise RuntimeError("Could not find numeric transformer in ColumnTransformer.")


def build_preprocessor(df: pd.DataFrame) -> tuple[ColumnTransformer, list[str]]:
    """Build a sklearn `ColumnTransformer` for numeric/ordinal/nominal features."""

    num = [c for c in df.columns if c not in NOMINAL_FEATURES + ORDINAL_FEATURES + ["borrower_id", "default"]]
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
            (
                "ord",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ord", OrdinalEncoder(categories=ORDINAL_CATEGORIES))]),
                ORDINAL_FEATURES,
            ),
            ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), NOMINAL_FEATURES),
        ]
    )
    return pre, num


def preprocess_data(
    df: pd.DataFrame,
    test_size: float,
    val_size: float,
    random_seed: int,
    pipeline_save_path: Path | str,
    scaler_save_path: Path | str | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer]:
    """Fit preprocessing + SMOTE (train only) and persist fitted artifacts."""

    data = engineer_features(df)
    X = data.drop(columns=["default", "borrower_id"]).copy()
    # Stabilize training by removing inf/-inf and clipping extreme numeric values.
    X = X.replace([np.inf, -np.inf], np.nan)
    for c in X.select_dtypes(include=[np.number]).columns:
        X[c] = np.clip(X[c], -1e6, 1e6)

    y = data["default"].astype(int).to_numpy()
    X_tv, X_test, y_tv, y_test = train_test_split(X, y, test_size=test_size, random_state=random_seed, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_size / (1 - test_size), random_state=random_seed, stratify=y_tv
    )

    pre, _ = build_preprocessor(pd.concat([X_train, pd.Series(y_train, name="default")], axis=1))
    X_train_t = pre.fit_transform(X_train)
    X_val_t = pre.transform(X_val)
    X_test_t = pre.transform(X_test)

    y_train_pre_smote = np.asarray(y_train)
    X_train_b, y_train_b = SMOTE(random_state=random_seed).fit_resample(X_train_t, y_train)

    p = Path(pipeline_save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pre, p)

    if scaler_save_path is not None:
        sp = Path(scaler_save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(_extract_numeric_scaler(pre), sp)

    return (
        np.asarray(X_train_b),
        np.asarray(X_val_t),
        np.asarray(X_test_t),
        np.asarray(y_train_b),
        np.asarray(y_val),
        np.asarray(y_test),
        y_train_pre_smote,
        pre,
    )


def transform_single_input(raw_input: Dict[str, object], preprocessor: ColumnTransformer) -> np.ndarray:
    """Transform a single raw borrower dict into the model feature vector."""

    return np.asarray(preprocessor.transform(engineer_features(pd.DataFrame([raw_input]))))


def transform_batch(raw_df: pd.DataFrame, preprocessor: ColumnTransformer) -> np.ndarray:
    """Transform a batch of raw borrower rows into model feature matrices."""

    return np.asarray(preprocessor.transform(engineer_features(raw_df)))
