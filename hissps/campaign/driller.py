from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from hissps.assay.assemble import HiSSPS
from hissps.campaign.optimization import build_optimizer, build_scheduler
from hissps.cores.splitting import CoreLoader
from hissps.legend.schema import TrainConfig
from hissps.reduction.objective import CombinedObjective


@dataclass
class TrainState:
    losses: list[float] = field(default_factory=list)
    steps: int = 0


class Driller:
    def __init__(
        self,
        student: HiSSPS,
        objective: CombinedObjective,
        config: TrainConfig,
        device: torch.device,
        teacher: HiSSPS | None = None,
    ) -> None:
        self.student = student.to(device)
        self.objective = objective
        self.config = config
        self.device = device
        self.teacher = teacher.to(device) if teacher is not None else None

    def run(self, loader: CoreLoader) -> TrainState:
        total_steps = self._planned_steps(len(loader))
        optimizer = build_optimizer(self.student, self.config)
        scheduler = build_scheduler(optimizer, self.config, total_steps)
        if self.teacher is not None:
            self.teacher.eval()
        self.student.train()
        state = TrainState()
        for _ in range(self.config.epochs):
            for batch in loader:
                image = batch.image.to(self.device)
                target = batch.label.to(self.device)
                student_out = self.student(image, batch.modality)
                teacher_out = None
                if self.teacher is not None:
                    with torch.no_grad():
                        teacher_out = self.teacher(image, batch.modality)
                breakdown = self.objective(student_out, target, teacher_out)
                optimizer.zero_grad()
                torch.autograd.backward(breakdown.total)
                nn.utils.clip_grad_norm_(self.student.parameters(), self.config.grad_clip)
                optimizer.step()
                scheduler.step()
                state.losses.append(float(breakdown.total.item()))
                state.steps += 1
                if 0 < self.config.max_steps <= state.steps:
                    return state
        return state

    def _planned_steps(self, batches: int) -> int:
        full = batches * self.config.epochs
        if self.config.max_steps > 0:
            return min(full, self.config.max_steps)
        return max(1, full)
