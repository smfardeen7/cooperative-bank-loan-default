from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import shap
import streamlit as st


def show_shap_waterfall(train_array: np.ndarray, single_vector: np.ndarray, predict_fn: Callable[[np.ndarray], np.ndarray]) -> None:
    """Render a SHAP waterfall for one borrower using a small background set."""

    bg = train_array[: min(200, train_array.shape[0])]
    x = np.asarray(single_vector, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)

    ex = shap.KernelExplainer(lambda a: predict_fn(a)[:, 1], bg)
    vals = ex.shap_values(x, nsamples=50)
    fn = [f"f_{i}" for i in range(x.shape[1])]
    w = shap.Explanation(values=vals[0], base_values=ex.expected_value, data=x[0], feature_names=fn)

    fig = plt.figure()
    shap.waterfall_plot(w, show=False)
    st.pyplot(fig)
    plt.close(fig)
