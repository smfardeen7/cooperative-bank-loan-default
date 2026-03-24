from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch

from app.components.about import render_about
from app.components.analytics import render_portfolio
from app.components.input_form import borrower_input_form
from app.components.performance import render_model_performance
from app.components.risk_gauge import risk_gauge
from app.components.shap_display import show_shap_waterfall
from src.model import LoanDefaultNet, ResidualLoanNet
from src.preprocessing import transform_batch, transform_single_input
from src.utils import load_config, load_torch_checkpoint


@st.cache_resource
def load_artifacts():
    """Load preprocessing + model + SHAP background samples."""

    cfg = load_config()
    pre = joblib.load(cfg["paths"]["pipeline_save"])
    ck = load_torch_checkpoint(cfg["paths"]["model_save"], map_location="cpu")
    m = LoanDefaultNet(ck["n_features"]) if ck.get("architecture", "LoanDefaultNet") == "LoanDefaultNet" else ResidualLoanNet(ck["n_features"])
    m.load_state_dict(ck["state_dict"])
    m.eval()

    bg_path = Path(cfg["paths"]["shap_background"])
    if bg_path.exists():
        z = np.load(bg_path)
        bg = z["X_bg"]
    else:
        bg = None

    return pre, m, bg


def pred_proba(arr: np.ndarray, m: torch.nn.Module) -> np.ndarray:
    """Return a (N,2) pseudo-probability matrix [p0, p1]."""

    with torch.no_grad():
        p1 = m(torch.tensor(arr, dtype=torch.float32)).numpy().ravel()
    return np.vstack([1 - p1, p1]).T


def main() -> None:
    st.set_page_config(layout="wide", page_title="Cooperative Loan Risk Dashboard")
    css = Path("app/assets/style.css")
    if css.exists():
        st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("", ["Loan Risk Assessor", "Portfolio Analytics", "Model Performance", "About"], label_visibility="collapsed")

    pre, m, bg = load_artifacts()

    if page == "Loan Risk Assessor":
        st.header("Loan risk assessor")
        d = borrower_input_form()
        if st.button("Predict risk", type="primary"):
            x = transform_single_input(d, pre)
            p = float(pred_proba(x, m)[0, 1])
            c1, c2 = st.columns([1, 1])
            with c1:
                st.metric("Probability of default", f"{p:.2%}")
                st.plotly_chart(risk_gauge(p), use_container_width=True)
            with c2:
                st.subheader("SHAP waterfall (local explanation)")
                if bg is None:
                    st.warning("SHAP background not found. Train the model (`python -m src.train`) to generate `models/shap_background.npz`.")
                else:
                    show_shap_waterfall(bg, x, lambda a: pred_proba(a, m))

    elif page == "Portfolio Analytics":
        st.header("Portfolio analytics")
        f = st.file_uploader("Upload borrower CSV", type=["csv"])
        if f is not None:
            df = pd.read_csv(f)
            # Portfolio upload should match training schema (engineered inside preprocessing for single rows,
            # but batch scoring expects the same raw columns as training data).
            raw = df.copy()
            x_mat = transform_batch(raw, pre)
            probs = pd.Series(pred_proba(np.asarray(x_mat), m)[:, 1], name="default_probability")
            render_portfolio(raw, probs)

    elif page == "Model Performance":
        st.header("Model performance")
        render_model_performance()

    else:
        render_about()


if __name__ == "__main__":
    main()
