from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F

from hissps.datum.notation import ForwardOutput, LossBreakdown
from hissps.reduction.distillation import DistillationLoss
from hissps.reduction.sparsity import gate_sparsity


class CombinedObjective(nn.Module):
    def __init__(
        self,
        alpha: float,
        beta: float,
        gamma: float,
        temperature: float,
        lam: float,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.lam = lam
        self.distill = DistillationLoss(temperature, gamma)

    def forward(
        self,
        student: ForwardOutput,
        target: Tensor,
        teacher: ForwardOutput | None = None,
    ) -> LossBreakdown:
        cross_entropy = F.cross_entropy(student.logits, target)
        gate_term = self.lam * gate_sparsity(student.gate).to(cross_entropy.device)
        if teacher is not None:
            distill_term = self.distill(
                student.logits,
                teacher.logits.detach(),
                student.level_means,
                [mean.detach() for mean in teacher.level_means],
            )
        else:
            distill_term = cross_entropy.new_zeros(())
        total = cross_entropy + self.alpha * gate_term + self.beta * distill_term
        return LossBreakdown(
            total=total,
            cross_entropy=cross_entropy,
            gate=gate_term,
            distillation=distill_term,
        )
