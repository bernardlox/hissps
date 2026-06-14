from __future__ import annotations

import torch
from torch import Tensor, nn

from hissps.assay.head import ClassificationHead
from hissps.column.strata import Downsample, Stratum, complexity_bound
from hissps.contacts.aggradation import BottomUpAggregation
from hissps.contacts.overburden import TopDownModulation
from hissps.datum.notation import ForwardOutput
from hissps.legend.schema import ModelConfig
from hissps.probes.calibration import ModalityCalibration
from hissps.probes.sonde import PatchSonde
from hissps.sieve.gate import SelectiveScanGate, straight_through

HiSSPSConfig = ModelConfig


class HiSSPS(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        dim = config.common_dim
        self.sonde = PatchSonde(config.in_channels, dim, config.patch_kernel, config.patch_stride)
        self.calibration = ModalityCalibration(dim)
        self.strata = nn.ModuleList(
            [
                Stratum(
                    dim,
                    config.state_dims[i],
                    config.blocks[i],
                    config.conv_kernel,
                    config.expand,
                    bidirectional=(i == 0),
                )
                for i in range(3)
            ]
        )
        self.downsamples = nn.ModuleList([Downsample(dim) for _ in range(2)])
        self.aggregations = nn.ModuleList([BottomUpAggregation(dim) for _ in range(2)])
        self.gate = SelectiveScanGate(dim, config.gate_hidden)
        self.modulation = TopDownModulation(dim, config.num_classes)
        num_levels = 3 if config.use_hierarchy else 1
        self.head = ClassificationHead(num_levels, dim, config.head_hidden, config.num_classes)

    def encode(self, image: Tensor, modality: int) -> tuple[Tensor, int, int]:
        feat = self.sonde(image)
        height, width = int(feat.shape[2]), int(feat.shape[3])
        seq = self.calibration(feat, modality)
        return seq, height, width

    def _flat_forward(self, seq: Tensor) -> ForwardOutput:
        stratum = self.strata[0]
        level = stratum(seq)
        mean = level.mean(dim=1)
        logits = self.head([mean])
        return ForwardOutput(logits=logits, level_means=[mean], coarse_logits=logits, gate=None)

    def forward(self, image: Tensor, modality: int = 0) -> ForwardOutput:
        seq, height, width = self.encode(image, modality)
        if not self.config.use_hierarchy:
            return self._flat_forward(seq)

        level1 = self.strata[0](seq)
        summary1 = self.aggregations[0](level1)
        down1, h2, w2 = self.downsamples[0](level1, height, width)
        level2 = self.strata[1](down1 + summary1.unsqueeze(1))
        summary2 = self.aggregations[1](level2)
        down2, _, _ = self.downsamples[1](level2, h2, w2)
        level3 = self.strata[2](down2 + summary2.unsqueeze(1))

        mean3 = level3.mean(dim=1)
        coarse, tau = self.modulation(mean3)

        gate_values: Tensor | None = None
        if self.config.use_gate:
            produced: Tensor = self.gate(seq)
            mask = straight_through(produced, tau)
            level1 = mask * level1 + (1.0 - mask) * seq
            gate_values = produced

        means = [level1.mean(dim=1), level2.mean(dim=1), mean3]
        logits = self.head(means)
        return ForwardOutput(
            logits=logits, level_means=means, coarse_logits=coarse, gate=gate_values
        )

    def complexity(self, level1_tokens: int) -> float:
        return complexity_bound(level1_tokens, list(self.config.state_dims))


class LogitsModule(nn.Module):
    def __init__(self, model: HiSSPS, modality: int = 0) -> None:
        super().__init__()
        self.model = model
        self.modality = modality

    def forward(self, image: Tensor) -> Tensor:
        logits: Tensor = self.model(image, self.modality).logits
        return logits


def build_model(config: ModelConfig) -> HiSSPS:
    return HiSSPS(config)


def gate_update_fraction(gate_values: Tensor, tau: Tensor) -> float:
    hard = (gate_values > tau).to(torch.float32)
    return float(hard.mean().item())
