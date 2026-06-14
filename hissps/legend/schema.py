from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    variant: str = "student"
    in_channels: int = 3
    num_classes: int = 4
    patch_kernel: int = 7
    patch_stride: int = 4
    state_dims: list[int] = field(default_factory=lambda: [32, 24, 16])
    blocks: list[int] = field(default_factory=lambda: [2, 3, 2])
    expand: int = 2
    conv_kernel: int = 3
    common_dim: int = 64
    head_hidden: int = 96
    gate_hidden: int = 32
    use_hierarchy: bool = True
    use_gate: bool = True


@dataclass
class DataConfig:
    source: str = "synthetic"
    modality: str = "histology"
    in_channels: int = 3
    image_size: int = 32
    num_classes: int = 4
    num_samples: int = 256
    batch_size: int = 16
    boundary_strength: float = 3.0
    manifest_path: str = ""
    folds: int = 5
    seed: int = 0


@dataclass
class TrainConfig:
    phase: str = "distill"
    epochs: int = 50
    max_steps: int = 0
    lr: float = 3e-4
    weight_decay: float = 0.05
    warmup_ratio: float = 0.1
    grad_clip: float = 1.0
    seed: int = 0
    temperature: float = 4.0
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 0.5
    lam: float = 0.1
    distill: bool = True


@dataclass
class QuantConfig:
    enabled: bool = True
    calibration_images: int = 500
    qat_epochs: int = 10
    acc_drop_threshold: float = 0.01
    precision: str = "int8"


@dataclass
class EdgeConfig:
    platform: str = "jetson_nano"
    gflops: float = 0.21


@dataclass
class ExperimentConfig:
    name: str = "main"
    output_dir: str = "runs/main"
    device: str = "auto"
    model: ModelConfig = field(default_factory=ModelConfig)
    teacher: ModelConfig = field(
        default_factory=lambda: ModelConfig(variant="teacher", state_dims=[64, 48, 32])
    )
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    edge: EdgeConfig = field(default_factory=EdgeConfig)
