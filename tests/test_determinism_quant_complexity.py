from __future__ import annotations

import torch

from _support import tiny_image, tiny_model
from hissps.column.strata import complexity_bound
from hissps.cores.boreholes import SyntheticCohort
from hissps.field.quantization import fake_quantize, post_training_quantize


def test_synthetic_cohort_deterministic() -> None:
    first = SyntheticCohort(8, 3, 32, 4, 3.0, 0, seed=7)
    second = SyntheticCohort(8, 3, 32, 4, 3.0, 0, seed=7)
    assert torch.allclose(first[0].image, second[0].image)
    assert first.label_list() == second.label_list()


def test_synthetic_cohort_seed_changes_signal() -> None:
    first = SyntheticCohort(8, 3, 32, 4, 3.0, 0, seed=7)
    other = SyntheticCohort(8, 3, 32, 4, 3.0, 0, seed=9)
    assert not torch.allclose(first[0].image, other[0].image)


def test_fake_quantize_round_trip_tolerance() -> None:
    tensor = torch.randn(64)
    scale = float(tensor.abs().max()) / 127.0
    quantized = fake_quantize(tensor, bits=8)
    assert torch.max(torch.abs(quantized - tensor)).item() <= scale * 1.001


def test_int8_parity_preserves_logits() -> None:
    torch.manual_seed(0)
    model = tiny_model(num_classes=4)
    model.eval()
    image = tiny_image(batch=2)
    reference = model(image, 0).logits
    quantized = post_training_quantize(model, bits=8)
    quantized.eval()
    perturbed = quantized(image, 0).logits
    assert torch.allclose(reference, perturbed, atol=0.5)


def test_complexity_bound_matches_formula() -> None:
    assert complexity_bound(64, [4, 4, 4]) == 64 * 4 + 16 * 4 + 4 * 4
