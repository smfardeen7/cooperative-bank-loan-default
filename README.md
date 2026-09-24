# Cooperative Bank Loan Default Risk (End-to-End)

![Source-derived architecture for Loan Default Research](docs/images/project-overview.png)

**Implementation overview:** From reproducible synthetic data to explainable predictions. [Source map and scope](docs/PORTFOLIO.md).

The public repository defaults to synthetic data. Research demonstration; no production lending deployment or decision system is claimed.

This repository contains a full pipeline for **synthetic data generation**, **EDA**, **feature engineering**, **preprocessing + SMOTE**, **classical baselines**, a **PyTorch neural baseline**, **evaluation**, **explainability (SHAP/LIME/PDP)**, and a **Streamlit dashboard**.

## Quickstart

Create and activate a virtual environment (repo includes `venv/` locally, but this is the standard workflow):

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
```

### Generate / validate data

```bash
python -m src.data_generator
python -m src.validate_data
```

### Train + evaluate + explain

```bash
python -m src.train
python -m src.evaluate
python -m src.explainability
```

### Run tests

```bash
pytest
```

### Launch dashboard

```bash
streamlit run app/app.py
```

## Configuration

Hyperparameters and paths live in `config.yaml` (dataset paths, split sizes, model architecture, training schedule, artifact locations).

## Notes

- Generated plots and large artifacts are ignored by git via `.gitignore` (see `reports/figures/` and `models/` patterns).
- If `data/raw/lending_club_loan_two.csv` is not present, `src.data_loader.load_project_dataset()` defaults to the synthetic CSV at `data/synthetic/cooperative_bank_loans.csv`.
- Large raw CSVs under `data/raw/` and generated processed CSVs under `data/processed/` are intentionally **gitignored** (place your own raw file locally if you want to train on real data).
