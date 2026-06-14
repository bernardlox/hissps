from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F


class Weathering:
    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.1,
        hue: float = 0.05,
        erase_prob: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.erase_prob = erase_prob
        self.generator = torch.Generator().manual_seed(seed)

    def _uniform(self, low: float, high: float) -> float:
        draw = torch.rand(1, generator=self.generator).item()
        return low + (high - low) * float(draw)

    def _rotate(self, image: Tensor) -> Tensor:
        angle = self._uniform(0.0, 2.0 * math.pi)
        cos, sin = math.cos(angle), math.sin(angle)
        theta = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0]], dtype=image.dtype)
        grid = F.affine_grid(theta.unsqueeze(0), [1, *image.shape], align_corners=False)
        rotated = F.grid_sample(image.unsqueeze(0), grid, align_corners=False)
        return rotated.squeeze(0)

    def _erase(self, image: Tensor) -> Tensor:
        if torch.rand(1, generator=self.generator).item() >= self.erase_prob:
            return image
        channels, height, width = image.shape
        erase_h = max(1, height // 4)
        erase_w = max(1, width // 4)
        top = int(self._uniform(0.0, float(height - erase_h)))
        left = int(self._uniform(0.0, float(width - erase_w)))
        image = image.clone()
        image[:, top : top + erase_h, left : left + erase_w] = 0.0
        return image

    def __call__(self, image: Tensor) -> Tensor:
        if torch.rand(1, generator=self.generator).item() < 0.5:
            image = torch.flip(image, dims=[2])
        if torch.rand(1, generator=self.generator).item() < 0.5:
            image = torch.flip(image, dims=[1])
        image = self._rotate(image)
        image = image * (1.0 + self._uniform(-self.brightness, self.brightness))
        mean = image.mean(dim=(1, 2), keepdim=True)
        image = mean + (image - mean) * (1.0 + self._uniform(-self.contrast, self.contrast))
        if image.shape[0] == 3:
            gray = image.mean(dim=0, keepdim=True)
            image = gray + (image - gray) * (1.0 + self._uniform(-self.saturation, self.saturation))
            image = image + self._uniform(-self.hue, self.hue)
        return self._erase(image)
