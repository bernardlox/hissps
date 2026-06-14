from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


class DistillationLoss(nn.Module):
    def __init__(self, temperature: float, gamma: float) -> None:
        super().__init__()
        self.temperature = temperature
        self.gamma = gamma

    def forward(
        self,
        student_logits: Tensor,
        teacher_logits: Tensor,
        student_means: list[Tensor],
        teacher_means: list[Tensor],
    ) -> Tensor:
        temp = self.temperature
        soft_student = F.log_softmax(student_logits / temp, dim=-1)
        soft_teacher = F.softmax(teacher_logits / temp, dim=-1)
        logit_term = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temp * temp)
        feature_term = student_logits.new_zeros(())
        for student_h, teacher_h in zip(student_means, teacher_means, strict=False):
            feature_term = feature_term + F.mse_loss(student_h, teacher_h)
        return logit_term + self.gamma * feature_term
