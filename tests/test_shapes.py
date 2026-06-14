from __future__ import annotations

import torch

from _support import tiny_image, tiny_model
from hissps.column.scan import SSMBlock
from hissps.probes.sonde import PatchSonde


def test_patch_sonde_histology_shape() -> None:
    sonde = PatchSonde(3, 64, kernel=7, stride=4)
    out = sonde(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 64, 56, 56)


def test_patch_sonde_radiograph_shape() -> None:
    sonde = PatchSonde(1, 64, kernel=16, stride=16)
    out = sonde(torch.randn(2, 1, 224, 224))
    assert out.shape == (2, 64, 14, 14)


def test_ssm_block_preserves_shape() -> None:
    block = SSMBlock(16, 4, conv_kernel=3, expand=2, bidirectional=True)
    seq = torch.randn(3, 20, 16)
    assert block(seq).shape == (3, 20, 16)


def test_model_forward_shapes() -> None:
    model = tiny_model(num_classes=4)
    output = model(tiny_image(batch=4), modality=0)
    assert output.logits.shape == (4, 4)
    assert len(output.level_means) == 3
    assert output.gate is not None


def test_flat_model_single_level() -> None:
    model = tiny_model(num_classes=4, use_hierarchy=False)
    output = model(tiny_image(batch=2), modality=0)
    assert output.logits.shape == (2, 4)
    assert len(output.level_means) == 1
    assert output.gate is None
