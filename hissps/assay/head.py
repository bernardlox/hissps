from __future__ import annotations

import torch
from torch import Tensor, nn


class ClassificationHead(nn.Module):
    def __init__(self, num_levels: int, common_dim: int, hidden: int, num_classes: int) -> None:
        super().__init__()
        self.projections = nn.ModuleList(
            [nn.Linear(common_dim, common_dim) for _ in range(num_levels)]
        )
        self.mlp = nn.Sequential(
            nn.Linear(num_levels * common_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, level_means: list[Tensor]) -> Tensor:
        parts = [proj(mean) for proj, mean in zip(self.projections, level_means, strict=False)]
        logits: Tensor = self.mlp(torch.cat(parts, dim=-1))
        return logits
