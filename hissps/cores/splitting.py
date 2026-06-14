from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

import torch

from hissps.datum.notation import Sample


class CohortDataset(Protocol):
    modality: int

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> Sample: ...


class CoreLoader:
    def __init__(
        self,
        dataset: CohortDataset,
        batch_size: int,
        shuffle: bool = False,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self) -> Iterator[Sample]:
        count = len(self.dataset)
        if self.shuffle:
            order = torch.randperm(count, generator=self.generator).tolist()
        else:
            order = list(range(count))
        for start in range(0, count, self.batch_size):
            indices = order[start : start + self.batch_size]
            images = torch.stack([self.dataset[i].image for i in indices])
            labels = torch.stack([self.dataset[i].label for i in indices])
            yield Sample(image=images, label=labels, modality=self.dataset.modality)

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


def stratified_folds(labels: list[int], folds: int, seed: int = 0) -> list[list[int]]:
    generator = torch.Generator().manual_seed(seed)
    buckets: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        buckets.setdefault(label, []).append(index)
    partitions: list[list[int]] = [[] for _ in range(folds)]
    for label in sorted(buckets):
        members = buckets[label]
        permuted = torch.randperm(len(members), generator=generator).tolist()
        for position, member_index in enumerate(permuted):
            partitions[position % folds].append(members[member_index])
    return partitions
