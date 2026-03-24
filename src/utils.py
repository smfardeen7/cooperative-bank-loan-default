from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def repo_root() -> Path:
    """Return the repository root directory."""

    return Path(__file__).resolve().parents[1]


def configure_runtime() -> None:
    """Set stable defaults for matplotlib/joblib/OpenMP in portable environments."""

    root = repo_root()
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".mplcache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(root / ".cache"))
    os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


def load_config(config_path: Path | str = "config.yaml") -> dict[str, Any]:
    """Load YAML configuration."""

    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seeds(seed: int) -> None:
    """Seed python/numpy/torch for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_torch_checkpoint(path: Path | str, map_location: str | torch.device = "cpu") -> dict:
    """Load a torch checkpoint across PyTorch versions.

    Newer PyTorch versions may require `weights_only=False` for checkpoints that
    include arbitrary Python objects (e.g., nested dict checkpoints).
    """

    p = Path(path)
    try:
        return torch.load(p, map_location=map_location, weights_only=False)  # type: ignore[call-arg]
    except TypeError:
        return torch.load(p, map_location=map_location)
