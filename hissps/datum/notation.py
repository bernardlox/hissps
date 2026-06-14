from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor


@dataclass
class Sample:
    image: Tensor
    label: Tensor
    modality: int


@dataclass
class ForwardOutput:
    logits: Tensor
    level_means: list[Tensor]
    coarse_logits: Tensor
    gate: Tensor | None = None


@dataclass
class LossBreakdown:
    total: Tensor
    cross_entropy: Tensor
    gate: Tensor
    distillation: Tensor


@dataclass
class MetricReport:
    accuracy: float
    macro_auc: float
    macro_f1: float
    sensitivity: float
    specificity: float
    support: int


@dataclass
class EdgeProfile:
    platform: str
    tdp_watts: float
    reference_latency_ms: float
    reference_memory_mb: float = field(default=0.0)
    reference_energy_j: float = field(default=0.0)
