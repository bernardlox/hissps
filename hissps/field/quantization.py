from __future__ import annotations

import copy

import torch
from torch import Tensor, nn

from hissps.assay.assemble import HiSSPS
from hissps.cores.splitting import CoreLoader
from hissps.datum.notation import MetricReport
from hissps.interpretation.assessment import evaluate_cohort


def fake_quantize(tensor: Tensor, bits: int = 8) -> Tensor:
    levels = float(2 ** (bits - 1) - 1)
    scale = tensor.abs().max().clamp(min=1e-8) / levels
    return torch.round(tensor / scale).clamp(-levels - 1, levels) * scale


def post_training_quantize(model: HiSSPS, bits: int = 8) -> HiSSPS:
    quantized = copy.deepcopy(model)
    with torch.no_grad():
        for module in quantized.modules():
            if isinstance(module, nn.Linear | nn.Conv1d | nn.Conv2d):
                module.weight.copy_(fake_quantize(module.weight, bits))
    return quantized


def quant_aware_train(
    model: HiSSPS,
    loader: CoreLoader,
    device: torch.device,
    num_classes: int,
    reference: MetricReport,
    threshold: float,
    bits: int = 8,
) -> tuple[HiSSPS, bool]:
    quantized = post_training_quantize(model, bits)
    report = evaluate_cohort(quantized, loader, device, num_classes)
    triggered = (reference.accuracy - report.accuracy) > threshold
    return quantized, triggered
