from __future__ import annotations

import torch
from torch import Tensor

from hissps.datum.notation import Sample
from hissps.legend.schema import DataConfig

_MODALITY_INDEX = {"histology": 0, "radiograph": 1}


class SyntheticCohort:
    def __init__(
        self,
        num_samples: int,
        in_channels: int,
        image_size: int,
        num_classes: int,
        boundary_strength: float,
        modality: int,
        seed: int,
    ) -> None:
        self.modality = modality
        self.num_classes = num_classes
        generator = torch.Generator().manual_seed(seed)
        axis = torch.linspace(-1.0, 1.0, image_size)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        radius = torch.sqrt(xx * xx + yy * yy)
        band = torch.exp(-((radius - 0.6) ** 2) / (2.0 * 0.05**2))
        angle = torch.atan2(yy, xx)
        self.images: list[Tensor] = []
        self.labels: list[Tensor] = []
        for _ in range(num_samples):
            label = int(torch.randint(0, num_classes, (1,), generator=generator).item())
            base = 0.1 * torch.randn(in_channels, image_size, image_size, generator=generator)
            pattern = torch.cos((label + 1) * angle) * band * boundary_strength
            image = base + pattern.unsqueeze(0).repeat(in_channels, 1, 1)
            self.images.append(image)
            self.labels.append(torch.tensor(label, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> Sample:
        return Sample(image=self.images[index], label=self.labels[index], modality=self.modality)

    def label_list(self) -> list[int]:
        return [int(label.item()) for label in self.labels]


class ManifestCohort:
    def __init__(self, manifest_path: str, modality: int) -> None:
        import yaml

        self.modality = modality
        with open(manifest_path, encoding="utf-8") as handle:
            entries = yaml.safe_load(handle)
        self.records: list[tuple[str, int]] = [
            (str(item["tensor"]), int(item["label"])) for item in entries["samples"]
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Sample:
        path, label = self.records[index]
        image: Tensor = torch.load(path)
        return Sample(
            image=image, label=torch.tensor(label, dtype=torch.long), modality=self.modality
        )

    def label_list(self) -> list[int]:
        return [label for _, label in self.records]


def build_cohort(config: DataConfig) -> SyntheticCohort | ManifestCohort:
    modality = _MODALITY_INDEX.get(config.modality, 0)
    if config.source == "manifest":
        return ManifestCohort(config.manifest_path, modality)
    return SyntheticCohort(
        num_samples=config.num_samples,
        in_channels=config.in_channels,
        image_size=config.image_size,
        num_classes=config.num_classes,
        boundary_strength=config.boundary_strength,
        modality=modality,
        seed=config.seed,
    )
