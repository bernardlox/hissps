from __future__ import annotations

import torch
from torch import Tensor, nn


def straight_through(values: Tensor, threshold: Tensor) -> Tensor:
    hard = (values > threshold).to(values.dtype)
    return hard + (values - values.detach())


class SelectiveScanGate(nn.Module):
    def __init__(self, dim: int, hidden: int = 32) -> None:
        super().__init__()
        self.first = nn.Linear(dim, hidden)
        self.second = nn.Linear(hidden, 1)

    def forward(self, x1: Tensor) -> Tensor:
        scores = self.second(torch.relu(self.first(x1)))
        return torch.sigmoid(scores)
