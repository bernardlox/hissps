from __future__ import annotations

from torch import Tensor, nn


class BottomUpAggregation(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, seq: Tensor) -> Tensor:
        summary: Tensor = self.proj(seq.mean(dim=1))
        return summary
