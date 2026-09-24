# Loan Default Research — implementation guide

Developed an end-to-end loan-default research pipeline with synthetic data generation, feature engineering, preprocessing and separate PyTorch, logistic, Random Forest and XGBoost baselines. Added evaluation and SHAP/LIME/PDP explainability code, plus a Streamlit dashboard for exploring inputs and model behaviour. The public workflow defaults to synthetic data. The models are comparisons rather than a combined neural/boosting ensemble, and the repository does not establish a production lending deployment or audited decision system.

![Source-derived architecture for Loan Default Research](images/project-overview.png)

The graphic describes the checked-in implementation. It is an architecture diagram, not a screenshot, a benchmark result or evidence of a live production deployment.

## Source map

- **Prepare features:** Synthetic generation, validation and preprocessing. See [src/preprocessing.py](../src/preprocessing.py).
- **Compare models:** PyTorch neural model plus classical and XGBoost baselines. See [src/train.py](../src/train.py).
- **Inspect behaviour:** Holdout metrics and feature explanations. See [src/baseline_models.py](../src/baseline_models.py).
- **Streamlit dashboard:** Inputs, predicted scores and SHAP visualisations. See [app/app.py](../app/app.py).

## Scope

The public repository defaults to synthetic data. Research demonstration; no production lending deployment or decision system is claimed.

This presentation was checked against source revision `87a7850648335462cb8a82af3ffa53db125d6afb` on September 24, 2026. The documentation update does not claim a new application test run, cloud deployment or performance measurement.
