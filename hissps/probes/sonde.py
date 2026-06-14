from __future__ import annotations

from torch import Tensor, nn


class PatchSonde(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, kernel: int, stride: int) -> None:
        super().__init__()
        padding = kernel // 2 if kernel > stride else 0
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=kernel, stride=stride, padding=padding
        )

    def forward(self, image: Tensor) -> Tensor:
        out: Tensor = self.proj(image)
        return out
