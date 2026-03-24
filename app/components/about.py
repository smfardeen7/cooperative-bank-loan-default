from __future__ import annotations

import streamlit as st


def render_about() -> None:
    """About page: dataset + methodology overview."""

    st.header("About this dashboard")
    st.markdown(
        """
This project predicts **loan default risk** for a cooperative-bank style lending workflow.

### Data dictionary (core borrower fields)
- **age**: Borrower age in years
- **monthly_income / other_income**: Income components (INR/month)
- **loan_amount / loan_tenure_months / interest_rate**: Loan terms
- **credit_score**: Bureau-style score (300–900)
- **total_outstanding_debt**: Existing obligations
- **collateral_value**: 0 indicates unsecured / missing collateral
- **past_defaults**: Prior delinquency count
- **default**: Target (1 = default, 0 = non-default)

### Methodology (high level)
- **Feature engineering**: EMI, debt/income, loan/income, utilization proxies, stability scores
- **Preprocessing**: Imputation + ordinal encoding + one-hot encoding + scaling + **SMOTE on train only**
- **Models**: Logistic regression, Random Forest, XGBoost, and a feed-forward neural network
- **Evaluation**: ROC-AUC / PR-AUC, confusion matrices, threshold analysis, SHAP/LIME explanations

### Notes
- If `data/raw/lending_club_loan_two.csv` is absent, the project uses a **synthetic** dataset under `data/synthetic/`.
"""
    )
