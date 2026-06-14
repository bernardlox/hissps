from __future__ import annotations

from torch import Tensor, nn

from hissps.column.scan import SSMBlock

_DOWNSAMPLE_FACTOR = [1, 2, 4]


class Stratum(nn.Module):
    def __init__(
        self,
        dim: int,
        state_dim: int,
        depth: int,
        conv_kernel: int,
        expand: int,
        bidirectional: bool,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [SSMBlock(dim, state_dim, conv_kernel, expand, bidirectional) for _ in range(depth)]
        )

    def forward(self, seq: Tensor) -> Tensor:
        for block in self.blocks:
            seq = block(seq)
        return seq


class Downsample(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel_size=2, stride=2)

    def forward(self, seq: Tensor, height: int, width: int) -> tuple[Tensor, int, int]:
        batch, _, dim = seq.shape
        grid = seq.transpose(1, 2).reshape(batch, dim, height, width)
        reduced = self.conv(grid)
        new_h, new_w = reduced.shape[2], reduced.shape[3]
        flat = reduced.flatten(2).transpose(1, 2)
        return flat, new_h, new_w


def complexity_bound(level1_tokens: int, state_dims: list[int]) -> float:
    total = 0.0
    for tokens_factor, dim in zip(_DOWNSAMPLE_FACTOR, state_dims, strict=False):
        total += (level1_tokens / (tokens_factor**2)) * dim
    return total
