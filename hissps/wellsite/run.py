from __future__ import annotations

import os
import sys

import torch

from hissps.assay.assemble import HiSSPS, build_model
from hissps.campaign.checkpoint import load_checkpoint
from hissps.campaign.program import _sync, run_training
from hissps.cores.boreholes import build_cohort
from hissps.cores.splitting import CoreLoader
from hissps.datum.hardware import parameter_count, select_device
from hissps.datum.journal import get_logger
from hissps.field.export import export_onnx
from hissps.field.telemetry import benchmark_edge
from hissps.interpretation.assessment import evaluate_cohort
from hissps.legend.presets import load_experiment
from hissps.legend.schema import ExperimentConfig

_LOGGER = get_logger("hissps.wellsite")


def _split_args(argv: list[str]) -> tuple[str | None, list[str]]:
    config_path: str | None = None
    overrides: list[str] = []
    index = 0
    while index < len(argv):
        if argv[index] == "--config":
            config_path = argv[index + 1]
            index += 2
        else:
            overrides.append(argv[index])
            index += 1
    return config_path, overrides


def _load(argv: list[str]) -> ExperimentConfig:
    config_path, overrides = _split_args(argv)
    return load_experiment(config_path, overrides)


def _student(config: ExperimentConfig) -> HiSSPS:
    model = build_model(_sync(config.model, config.data))
    checkpoint = os.path.join(config.output_dir, "model.pt")
    if os.path.exists(checkpoint):
        load_checkpoint(checkpoint, model)
    return model


def verb_train(config: ExperimentConfig) -> None:
    result = run_training(config)
    final = result.state.losses[-1] if result.state.losses else float("nan")
    _LOGGER.info(
        "checkpoint=%s steps=%d final_loss=%.4f", result.checkpoint_path, result.state.steps, final
    )


def verb_evaluate(config: ExperimentConfig) -> None:
    device = select_device(config.device)
    model = _student(config)
    cohort = build_cohort(config.data)
    loader = CoreLoader(cohort, config.data.batch_size)
    report = evaluate_cohort(model, loader, device, config.data.num_classes)
    _LOGGER.info(
        "acc=%.4f auc=%.4f f1=%.4f sens=%.4f spec=%.4f n=%d",
        report.accuracy,
        report.macro_auc,
        report.macro_f1,
        report.sensitivity,
        report.specificity,
        report.support,
    )


def verb_infer(config: ExperimentConfig) -> None:
    device = select_device(config.device)
    model = _student(config).to(device)
    model.eval()
    cohort = build_cohort(config.data)
    loader = CoreLoader(cohort, config.data.batch_size)
    batch = next(iter(loader))
    with torch.no_grad():
        output = model(batch.image.to(device), batch.modality)
    predictions = output.logits.argmax(dim=-1).tolist()
    _LOGGER.info("predictions=%s", predictions)


def verb_export(config: ExperimentConfig) -> None:
    model = _student(config)
    model.eval()
    example = torch.randn(
        1, config.data.in_channels, config.data.image_size, config.data.image_size
    )
    path = os.path.join(config.output_dir, "model.onnx")
    os.makedirs(config.output_dir, exist_ok=True)
    export_onnx(model, path, example)
    _LOGGER.info("exported=%s", path)


def verb_benchmark(config: ExperimentConfig) -> None:
    model = _student(config)
    params = parameter_count(model)
    report = benchmark_edge(params, config.edge.gflops, config.edge.platform)
    _LOGGER.info(
        "platform=%s params=%d latency_ms=%.2f throughput=%.1f memory_mb=%.1f energy_j=%.3f",
        config.edge.platform,
        params,
        report["latency_ms"],
        report["throughput_img_s"],
        report["memory_mb"],
        report["energy_j"],
    )


_VERBS = {
    "train": verb_train,
    "evaluate": verb_evaluate,
    "infer": verb_infer,
    "export": verb_export,
    "benchmark": verb_benchmark,
}


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        _LOGGER.info(
            "usage: hissps {train|evaluate|infer|export|benchmark} [--config PATH] [overrides]"
        )
        return 0
    verb = arguments[0]
    handler = _VERBS.get(verb)
    if handler is None:
        _LOGGER.error("unknown verb: %s", verb)
        return 2
    config = _load(arguments[1:])
    handler(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
