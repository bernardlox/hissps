from __future__ import annotations

import torch
from torch import Tensor


def gate_sparsity(gate_values: Tensor | None) -> Tensor:
    if gate_values is None:
        return torch.zeros(())
    mean: Tensor = gate_values.mean()
    return mean
