from __future__ import annotations

import torch
from torch import Tensor

from hissps.assay.assemble import HiSSPS, LogitsModule


def export_onnx(model: HiSSPS, path: str, example: Tensor, modality: int = 0) -> str:
    wrapper = LogitsModule(model, modality)
    wrapper.eval()
    torch.onnx.export(
        wrapper,
        (example,),
        path,
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    return path
