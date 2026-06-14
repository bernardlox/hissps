from __future__ import annotations

import torch

from hissps.assay.assemble import HiSSPS, build_model
from hissps.legend.schema import ModelConfig


def tiny_config(
    num_classes: int = 4,
    in_channels: int = 3,
    use_hierarchy: bool = True,
    use_gate: bool = True,
) -> ModelConfig:
    return ModelConfig(
        variant="student",
        in_channels=in_channels,
        num_classes=num_classes,
        patch_kernel=7,
        patch_stride=4,
        state_dims=[4, 4, 4],
        blocks=[1, 1, 1],
        expand=2,
        conv_kernel=3,
        common_dim=16,
        head_hidden=16,
        gate_hidden=8,
        use_hierarchy=use_hierarchy,
        use_gate=use_gate,
    )


def tiny_model(
    num_classes: int = 4,
    in_channels: int = 3,
    use_hierarchy: bool = True,
    use_gate: bool = True,
) -> HiSSPS:
    return build_model(tiny_config(num_classes, in_channels, use_hierarchy, use_gate))


def tiny_image(batch: int = 4, in_channels: int = 3, size: int = 32) -> torch.Tensor:
    return torch.randn(batch, in_channels, size, size)
