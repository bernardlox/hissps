from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from enum import Enum

import torch

from hissps.assay.assemble import HiSSPS, build_model
from hissps.campaign.checkpoint import save_checkpoint
from hissps.campaign.driller import Driller, TrainState
from hissps.campaign.optimization import build_optimizer
from hissps.campaign.seeding import set_seed
from hissps.cores.boreholes import build_cohort
from hissps.cores.splitting import CoreLoader
from hissps.datum.hardware import select_device
from hissps.datum.journal import get_logger
from hissps.legend.schema import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from hissps.reduction.objective import CombinedObjective


class Phase(str, Enum):
    TEACHER_PRETRAIN = "teacher_pretrain"
    MODALITY_FINETUNE = "modality_finetune"
    DISTILL = "distill"
    QUANTIZE = "quantize"
    DEPLOY = "deploy"


def five_phase_plan() -> list[Phase]:
    return [
        Phase.TEACHER_PRETRAIN,
        Phase.MODALITY_FINETUNE,
        Phase.DISTILL,
        Phase.QUANTIZE,
        Phase.DEPLOY,
    ]


@dataclass
class ProgramResult:
    state: TrainState
    student: HiSSPS
    teacher: HiSSPS | None
    device: torch.device
    checkpoint_path: str


def _sync(model_config: ModelConfig, data: DataConfig) -> ModelConfig:
    synced = copy.deepcopy(model_config)
    synced.num_classes = data.num_classes
    synced.in_channels = data.in_channels
    return synced


def build_objective(train: TrainConfig) -> CombinedObjective:
    return CombinedObjective(train.alpha, train.beta, train.gamma, train.temperature, train.lam)


def run_training(config: ExperimentConfig) -> ProgramResult:
    logger = get_logger("hissps.campaign")
    set_seed(config.train.seed)
    device = select_device(config.device)
    cohort = build_cohort(config.data)
    loader = CoreLoader(cohort, config.data.batch_size, shuffle=True, seed=config.train.seed)
    objective = build_objective(config.train)

    student = build_model(_sync(config.model, config.data))
    teacher: HiSSPS | None = None
    if config.train.distill:
        teacher = build_model(_sync(config.teacher, config.data))
        Driller(teacher, objective, config.train, device, None).run(loader)
        state = Driller(student, objective, config.train, device, teacher).run(loader)
    else:
        state = Driller(student, objective, config.train, device, None).run(loader)

    checkpoint_path = os.path.join(config.output_dir, "model.pt")
    optimizer = build_optimizer(student, config.train)
    save_checkpoint(checkpoint_path, student, optimizer, state.steps, config.train.seed)
    final = state.losses[-1] if state.losses else float("nan")
    logger.info("training finished steps=%d final_loss=%.4f", state.steps, final)
    return ProgramResult(
        state=state,
        student=student,
        teacher=teacher,
        device=device,
        checkpoint_path=checkpoint_path,
    )
