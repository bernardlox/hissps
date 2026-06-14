from __future__ import annotations

import torch

from hissps.assay.assemble import gate_update_fraction
from hissps.contacts.aggradation import BottomUpAggregation
from hissps.contacts.overburden import TopDownModulation
from hissps.reduction.sparsity import gate_sparsity
from hissps.sieve.gate import SelectiveScanGate, straight_through


def test_gate_outputs_unit_interval() -> None:
    gate = SelectiveScanGate(16, hidden=8)
    values = gate(torch.randn(2, 30, 16)).detach()
    assert values.shape == (2, 30, 1)
    assert float(values.min()) >= 0.0 and float(values.max()) <= 1.0


def test_straight_through_gradient_is_identity() -> None:
    values = torch.rand(4, 10, 1, requires_grad=True)
    tau = torch.full((4, 1, 1), 0.5)
    out = straight_through(values, tau).sum()
    out.backward()
    assert values.grad is not None
    assert torch.allclose(values.grad, torch.ones_like(values))


def test_sparsity_equals_mean_gate() -> None:
    values = torch.rand(3, 12, 1)
    assert torch.allclose(gate_sparsity(values), values.mean())


def test_gate_update_fraction_in_unit_interval() -> None:
    values = torch.rand(5, 40, 1)
    tau = torch.full((5, 1, 1), 0.5)
    fraction = gate_update_fraction(values, tau)
    assert 0.0 <= fraction <= 1.0


def test_bottom_up_aggregation_is_projected_mean() -> None:
    module = BottomUpAggregation(8)
    with torch.no_grad():
        module.proj.weight.copy_(torch.eye(8))
        module.proj.bias.zero_()
    seq = torch.randn(2, 7, 8)
    assert torch.allclose(module(seq), seq.mean(dim=1), atol=1e-6)


def test_top_down_threshold_is_probability() -> None:
    module = TopDownModulation(8, num_classes=4)
    coarse, tau = module(torch.randn(3, 8))
    tau = tau.detach()
    assert coarse.shape == (3, 4)
    assert tau.shape == (3, 1, 1)
    assert float(tau.min()) > 0.0 and float(tau.max()) < 1.0
