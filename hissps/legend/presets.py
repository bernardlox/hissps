from __future__ import annotations

import pyrallis

from hissps.legend.schema import ExperimentConfig


def load_experiment(
    config_path: str | None = None, overrides: list[str] | None = None
) -> ExperimentConfig:
    cfg: ExperimentConfig = pyrallis.parse(
        config_class=ExperimentConfig,
        config_path=config_path,
        args=overrides if overrides is not None else [],
    )
    return cfg


def dump_experiment(cfg: ExperimentConfig, path: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        pyrallis.dump(cfg, handle)
