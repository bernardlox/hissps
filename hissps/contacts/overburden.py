from __future__ import annotations

import torch
from torch import Tensor, nn


class TopDownModulation(nn.Module):
    def __init__(self, dim: int, num_classes: int) -> None:
        super().__init__()
        self.classify = nn.Linear(dim, num_classes)
        self.threshold = nn.Linear(num_classes, 1)

    def forward(self, level3_mean: Tensor) -> tuple[Tensor, Tensor]:
        coarse: Tensor = self.classify(level3_mean)
        p3 = torch.softmax(coarse, dim=-1)
        tau = torch.sigmoid(self.threshold(p3))
        return coarse, tau.unsqueeze(1)
