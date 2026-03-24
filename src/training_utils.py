from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EarlyStopping:
    """Minimal early-stopping helper for training loops.

    The monitor is expected to decrease (e.g., validation loss).

    Args:
        patience: Number of epochs to wait for improvement before stopping.
        min_delta: Minimum change in the monitored value to qualify as improvement.
    """

    patience: int = 10
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        self.best: float | None = None
        self.wait: int = 0

    def step(self, value: float) -> bool:
        """Update internal state and return True if training should stop."""

        if self.best is None or value < (self.best - self.min_delta):
            self.best = float(value)
            self.wait = 0
            return False

        self.wait += 1
        return self.wait >= self.patience
