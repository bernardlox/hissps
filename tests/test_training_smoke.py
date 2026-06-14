from __future__ import annotations

from pathlib import Path

from hissps.campaign.program import run_training
from hissps.legend.presets import load_experiment

_SMOKE = str(Path(__file__).resolve().parents[1] / "configs" / "experiment" / "_smoke.yaml")


def test_training_smoke_reduces_loss(tmp_path: Path) -> None:
    config = load_experiment(_SMOKE)
    config.output_dir = str(tmp_path / "smoke")
    config.train.max_steps = 0
    config.train.epochs = 8
    result = run_training(config)
    losses = result.state.losses
    assert len(losses) >= 6
    first = sum(losses[:3]) / 3.0
    last = sum(losses[-3:]) / 3.0
    assert last < first
    assert Path(result.checkpoint_path).exists()
