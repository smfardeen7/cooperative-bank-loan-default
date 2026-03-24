from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


def render_model_performance(figures_dir: Path = Path("reports/figures")) -> None:
    """Show benchmark metrics and a few key evaluation plots."""

    csv_path = figures_dir / "model_comparison.csv"
    if csv_path.exists():
        st.subheader("Model comparison (test set)")
        st.dataframe(pd.read_csv(csv_path), use_container_width=True)
    else:
        st.info("Run `python -m src.evaluate` to generate `model_comparison.csv`.")

    cols = st.columns(3)
    for i, name in enumerate(["dl_roc_curve.png", "dl_pr_curve.png", "dl_confusion_matrix.png"]):
        p = figures_dir / name
        if p.exists():
            cols[i % 3].image(str(p), use_column_width=True)
