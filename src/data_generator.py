from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.feature_engineering import engineer_features
from src.utils import configure_runtime, load_config, set_seeds

configure_runtime()


def generate_synthetic_data(n_rows: int = 12000) -> pd.DataFrame:
    """Generate a synthetic cooperative-bank style loan dataset with realistic correlations."""
    rng=np.random.default_rng(42)
    df=pd.DataFrame({
        "borrower_id":[f"B{n:06d}" for n in range(1,n_rows+1)],"age":rng.integers(21,71,n_rows),"gender":rng.choice(["Male","Female","Other"],n_rows,p=[0.51,0.47,0.02]),
        "marital_status":rng.choice(["Single","Married","Divorced","Widowed"],n_rows,p=[0.35,0.55,0.07,0.03]),"dependents":rng.integers(0,7,n_rows),
        "education":rng.choice(["Below Secondary","Secondary","Graduate","Post-Graduate"],n_rows,p=[0.22,0.38,0.31,0.09]),"residence_type":rng.choice(["Own","Rent","Family"],n_rows,p=[0.44,0.34,0.22]),
        "years_at_current_residence":rng.integers(0,31,n_rows),"employment_type":rng.choice(["Salaried","Self-Employed","Business","Agriculture","Daily-Wage"],n_rows,p=[0.36,0.2,0.16,0.16,0.12]),
        "employer_type":rng.choice(["Government","Private","Self","Cooperative","NA"],n_rows,p=[0.12,0.4,0.26,0.15,0.07]),"years_of_experience":rng.integers(0,41,n_rows),
        "monthly_income":np.clip(rng.lognormal(np.log(42000),0.8,n_rows),5000,500000),"other_income":np.clip(rng.gamma(2.0,7000,n_rows),0,100000),
        "loan_amount":np.clip(rng.lognormal(np.log(500000),1.0,n_rows),10000,5000000),"loan_tenure_months":rng.integers(6,361,n_rows),"interest_rate":rng.uniform(6,24,n_rows),
        "loan_purpose":rng.choice(["Agriculture","Housing","Education","Business","Personal","Vehicle","Medical"],n_rows),"guarantor":rng.choice(["Yes","No"],n_rows,p=[0.42,0.58]),
        "number_of_existing_loans":rng.integers(0,6,n_rows),"credit_score":np.clip(rng.normal(650,90,n_rows),300,900),"past_defaults":rng.choice([0,1,2,3],n_rows,p=[0.74,0.16,0.07,0.03]),
        "total_outstanding_debt":np.clip(rng.lognormal(np.log(150000),1.1,n_rows),0,3000000),"number_of_credit_inquiries_last_6_months":rng.integers(0,11,n_rows),
        "is_existing_customer":rng.choice(["Yes","No"],n_rows,p=[0.61,0.39]),"years_with_bank":rng.integers(0,31,n_rows),"savings_account_balance":np.clip(rng.lognormal(np.log(75000),1.0,n_rows),0,1000000),"has_insurance":rng.choice(["Yes","No"],n_rows,p=[0.52,0.48]),
    })
    col=df["loan_amount"].to_numpy()*rng.uniform(0,2,n_rows); col[rng.random(n_rows)<0.22]=0; df["collateral_value"]=col
    df["months_since_last_default"]=np.where(df["past_defaults"]>0,rng.integers(0,121,n_rows),np.nan)
    x=engineer_features(df)
    z=-3.5+0.9*(x["credit_score"]<580)+1.2*(x["debt_to_income_ratio"]>0.8)+1.0*(x["past_defaults"]>=1)+1.2*(x["is_unsecured"]==1)+0.9*(x["loan_to_income_ratio"]>1.4)+0.7*x["employment_type"].isin(["Daily-Wage","Agriculture"])+0.4*(x["number_of_credit_inquiries_last_6_months"]>=5)-0.4*(x["has_insurance"]=="Yes")
    p=1/(1+np.exp(-z)); df["default"]=(rng.random(n_rows)<p).astype(int); return df

def main() -> None:
    """CLI entrypoint: writes `data/synthetic/cooperative_bank_loans.csv`."""

    cfg = load_config()
    set_seeds(int(cfg["data"]["random_seed"]))
    out = Path(cfg["data"]["synthetic_path"])
    out.mkdir(parents=True, exist_ok=True)
    generate_synthetic_data().to_csv(out / "cooperative_bank_loans.csv", index=False)


if __name__ == "__main__":
    main()
