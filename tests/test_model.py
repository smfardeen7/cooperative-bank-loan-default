from __future__ import annotations

import torch

from src.model import LoanDefaultNet


def test_model_forward_shape_and_range() -> None:
    m = LoanDefaultNet(20)
    y = m(torch.randn(16, 20))
    assert y.shape == (16, 1)
    assert torch.all(y >= 0) and torch.all(y <= 1)


def test_model_save_load() -> None:
    m = LoanDefaultNet(10)
    s = m.state_dict()
    m2 = LoanDefaultNet(10)
    m2.load_state_dict(s)
    m.eval()
    m2.eval()
    x = torch.randn(2, 10)
    assert torch.allclose(m(x), m2(x), atol=1e-6)
