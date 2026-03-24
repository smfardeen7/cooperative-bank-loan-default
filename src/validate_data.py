from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import load_config


def validate_dataset(csv_path: Path) -> dict[str, object]:
    """Validate a borrower-level dataset CSV and return a small summary dict."""

    df = pd.read_csv(csv_path)

    summary: dict[str, object] = {
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "missing_counts": df.isna().sum().to_dict(),
        "target_mean": float(df["default"].mean()) if "default" in df.columns else None,
    }

    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    ranges = {}
    for c in numeric:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        ranges[c] = {"min": float(s.min()), "max": float(s.max())}
    summary["numeric_ranges"] = ranges

    return summary


def main() -> None:
    cfg = load_config()
    p = Path(cfg["data"]["synthetic_dataset"])
    print(validate_dataset(p))


if __name__ == "__main__":
    main()
