from __future__ import annotations

import torch

from _support import tiny_model
from hissps.cores.boreholes import SyntheticCohort
from hissps.cores.splitting import CoreLoader
from hissps.reduction.distillation import DistillationLoss


def _single_batch() -> tuple[torch.Tensor, torch.Tensor]:
    cohort = SyntheticCohort(
        num_samples=8,
        in_channels=3,
        image_size=32,
        num_classes=4,
        boundary_strength=4.0,
        modality=0,
        seed=0,
    )
    loader = CoreLoader(cohort, batch_size=8)
    batch = next(iter(loader))
    return batch.image, batch.label


def test_overfit_single_batch() -> None:
    torch.manual_seed(0)
    model = tiny_model(num_classes=4)
    images, labels = _single_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    first_loss = None
    for _ in range(120):
        optimizer.zero_grad()
        logits = model(images, 0).logits
        loss = torch.nn.functional.cross_entropy(logits, labels)
        if first_loss is None:
            first_loss = float(loss.item())
        torch.autograd.backward(loss)
        optimizer.step()
    accuracy = float((model(images, 0).logits.argmax(dim=-1) == labels).float().mean())
    assert accuracy >= 0.75
    assert float(loss.item()) < first_loss


def test_distillation_matches_when_identical() -> None:
    criterion = DistillationLoss(temperature=4.0, gamma=0.5)
    logits = torch.randn(4, 4)
    means = [torch.randn(4, 16) for _ in range(3)]
    same = criterion(logits, logits, means, means)
    other = criterion(logits, torch.randn(4, 4), means, [m + 1.0 for m in means])
    assert float(same.item()) < float(other.item())
    assert float(same.item()) >= -1e-4
