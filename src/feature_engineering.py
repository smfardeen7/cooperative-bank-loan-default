from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_emi(loan_amount: pd.Series, interest_rate: pd.Series, tenure: pd.Series) -> pd.Series:
    """Compute equated monthly installment (EMI) using standard amortization."""

    r = (interest_rate / 100) / 12
    n = tenure.clip(lower=1)
    num = loan_amount * r * np.power(1 + r, n)
    den = np.power(1 + r, n) - 1
    return pd.Series(np.where(den == 0, loan_amount / n, num / den), index=loan_amount.index)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features used by preprocessing and modeling."""

    o = df.copy()
    o["total_income"] = o["monthly_income"] + o["other_income"]
    o["debt_to_income_ratio"] = o["total_outstanding_debt"] / (o["monthly_income"].clip(lower=1) * 12)
    o["emi"] = calculate_emi(o["loan_amount"], o["interest_rate"], o["loan_tenure_months"])
    o["emi_to_income_ratio"] = o["emi"] / o["monthly_income"].clip(lower=1)
    o["loan_to_collateral_ratio"] = np.where(o["collateral_value"] <= 0, 999, o["loan_amount"] / o["collateral_value"].clip(lower=1))
    o["loan_to_income_ratio"] = o["loan_amount"] / (o["total_income"].clip(lower=1) * 12)
    o["credit_utilization_proxy"] = o["total_outstanding_debt"] / (o["credit_score"].clip(lower=300) * 1000)
    o["is_unsecured"] = (o["collateral_value"] <= 0).astype(int)
    o["age_at_loan_end"] = o["age"] + (o["loan_tenure_months"] / 12)
    o["income_stability_score"] = o["years_of_experience"] * np.where(o["employment_type"].isin(["Salaried", "Government"]), 1, 0.5)
    o["months_since_last_default"] = o["months_since_last_default"].fillna(120)

    # Verify engineered numeric columns are finite (NaN/Inf should not propagate downstream).
    engineered_num = [
        "total_income",
        "debt_to_income_ratio",
        "emi",
        "emi_to_income_ratio",
        "loan_to_collateral_ratio",
        "loan_to_income_ratio",
        "credit_utilization_proxy",
        "age_at_loan_end",
        "income_stability_score",
        "months_since_last_default",
    ]
    for c in engineered_num:
        if c in o.columns and pd.api.types.is_numeric_dtype(o[c]):
            if not np.isfinite(o[c].fillna(0)).all():
                raise ValueError(f"Non-finite values detected in engineered feature: {c}")

    return o
