from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generator import generate_synthetic_data


def _to_int_years(series: pd.Series) -> pd.Series:
    """Parse Lending Club-style `emp_length` strings into integer years."""
    cleaned = (
        series.astype(str)
        .str.replace("+ years", "", regex=False)
        .str.replace(" years", "", regex=False)
        .str.replace(" year", "", regex=False)
        .str.replace("< 1", "0", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce").fillna(0).clip(0, 40).astype(int)


def _to_term_months(series: pd.Series) -> pd.Series:
    """Parse `term` strings like `36 months` into an integer month count."""
    vals = series.astype(str).str.extract(r"(\d+)")[0]
    return pd.to_numeric(vals, errors="coerce").fillna(36).clip(6, 360).astype(int)


def _to_float(series: pd.Series, low: float, high: float, fill: float) -> pd.Series:
    """Coerce a series to float, fill NaNs, and clip to `[low, high]`."""
    return pd.to_numeric(series, errors="coerce").fillna(fill).clip(low, high)


def load_project_dataset(config: dict) -> pd.DataFrame:
    """Load the modeling dataset.

    Priority:
    - If `data.synthetic_dataset` exists on disk, load it (CSV).
    - Else if `data.raw_file` exists on disk, map Lending Club columns.
    - Else generate an in-memory synthetic dataset for local experimentation.
    """

    synthetic_file = Path(config["data"].get("synthetic_dataset", "data/synthetic/cooperative_bank_loans.csv"))
    if synthetic_file.exists():
        return pd.read_csv(synthetic_file)

    raw_file = Path(config["data"].get("raw_file", "data/raw/lending_club_loan_two.csv"))
    if not raw_file.exists():
        return generate_synthetic_data(12000)

    raw = pd.read_csv(raw_file)
    n = len(raw)
    rng = np.random.default_rng(config["data"].get("random_seed", 42))

    term_months = _to_term_months(raw.get("term", pd.Series(["36 months"] * n)))
    annual_inc = _to_float(raw.get("annual_inc", 0), 60000, 6000000, 480000)
    monthly_income = (annual_inc / 12).clip(5000, 500000)
    loan_amount = _to_float(raw.get("loan_amnt", 0), 10000, 5000000, 300000)
    int_rate = _to_float(raw.get("int_rate", 12.0), 6, 24, 12.0)
    dti = _to_float(raw.get("dti", 0), 0, 60, 12)
    revol_bal = _to_float(raw.get("revol_bal", 0), 0, 3000000, 100000)

    loan_status = raw.get("loan_status", pd.Series(["Fully Paid"] * n)).astype(str).str.lower()
    default = loan_status.str.contains("charged off|default|late").astype(int)

    home_ownership = raw.get("home_ownership", pd.Series(["RENT"] * n)).astype(str).str.upper()
    residence_type = np.where(home_ownership.isin(["OWN", "MORTGAGE"]), "Own", np.where(home_ownership == "RENT", "Rent", "Family"))

    emp_length = _to_int_years(raw.get("emp_length", pd.Series(["0 years"] * n)))
    employment_type = np.where(emp_length >= 5, "Salaried", "Self-Employed")
    employer_type = np.where(employment_type == "Salaried", "Private", "Self")

    purpose_map = {
        "small_business": "Business",
        "house": "Housing",
        "home_improvement": "Housing",
        "debt_consolidation": "Personal",
        "credit_card": "Personal",
        "car": "Vehicle",
        "medical": "Medical",
        "major_purchase": "Personal",
        "vacation": "Personal",
        "moving": "Personal",
        "wedding": "Personal",
        "renewable_energy": "Business",
        "educational": "Education",
    }
    purpose_raw = raw.get("purpose", pd.Series(["personal"] * n)).astype(str).str.lower()
    loan_purpose = purpose_raw.map(purpose_map).fillna("Personal")

    df = pd.DataFrame(
        {
            "borrower_id": [f"LC_{i:07d}" for i in range(1, n + 1)],
            "age": rng.integers(21, 71, n),
            "gender": rng.choice(["Male", "Female", "Other"], n, p=[0.5, 0.48, 0.02]),
            "marital_status": rng.choice(["Single", "Married", "Divorced", "Widowed"], n, p=[0.33, 0.56, 0.08, 0.03]),
            "dependents": rng.integers(0, 7, n),
            "education": rng.choice(["Below Secondary", "Secondary", "Graduate", "Post-Graduate"], n, p=[0.2, 0.4, 0.3, 0.1]),
            "residence_type": residence_type,
            "years_at_current_residence": rng.integers(0, 31, n),
            "employment_type": employment_type,
            "employer_type": employer_type,
            "years_of_experience": emp_length,
            "monthly_income": monthly_income,
            "other_income": np.zeros(n),
            "loan_amount": loan_amount,
            "loan_tenure_months": term_months,
            "interest_rate": int_rate,
            "loan_purpose": loan_purpose,
            "collateral_value": np.where(home_ownership == "RENT", 0, loan_amount * 0.8),
            "guarantor": np.where(raw.get("verification_status", pd.Series(["Verified"] * n)).astype(str).str.contains("Verified"), "Yes", "No"),
            "number_of_existing_loans": _to_float(raw.get("open_acc", 0), 0, 5, 1).astype(int),
            "credit_score": (720 - (dti * 5)).clip(300, 900),
            "past_defaults": _to_float(raw.get("pub_rec_bankruptcies", 0), 0, 3, 0).astype(int),
            "months_since_last_default": rng.integers(0, 121, n),
            "total_outstanding_debt": revol_bal,
            "number_of_credit_inquiries_last_6_months": _to_float(raw.get("pub_rec", 0), 0, 10, 1).astype(int),
            "is_existing_customer": "Yes",
            "years_with_bank": rng.integers(0, 31, n),
            "savings_account_balance": np.clip(monthly_income * rng.uniform(0.5, 8.0, n), 0, 1000000),
            "has_insurance": rng.choice(["Yes", "No"], n, p=[0.55, 0.45]),
            "default": default,
        }
    )

    # If the mapped target is too skewed, rebalance mildly for stable training.
    if df["default"].mean() < 0.05 or df["default"].mean() > 0.5:
        p = (0.06 + (dti / 100) + (df["past_defaults"] * 0.1)).clip(0.03, 0.45)
        df["default"] = (rng.random(n) < p).astype(int)

    return df
