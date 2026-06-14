from __future__ import annotations

from torch import Tensor, nn


class ModalityCalibration(nn.Module):
    def __init__(self, dim: int, num_modalities: int = 2) -> None:
        super().__init__()
        self.token = nn.Embedding(num_modalities, dim)
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_modalities)])

    def forward(self, feat: Tensor, modality: int) -> Tensor:
        channels = feat.shape[1]
        biased = feat + self.token.weight[modality].view(1, channels, 1, 1)
        seq = biased.flatten(2).transpose(1, 2)
        norm = self.norms[modality]
        normed: Tensor = norm(seq)
        return normed
