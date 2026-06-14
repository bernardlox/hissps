from __future__ import annotations

import torch
from torch import Tensor


def macenko_normalize(image: Tensor, beta: float = 0.15, alpha: float = 1.0) -> Tensor:
    channels, height, width = image.shape
    if channels != 3:
        return image
    flat = image.reshape(3, -1).clamp(min=1e-6, max=1.0)
    optical_density = -torch.log(flat)
    mask = optical_density.sum(0) > beta
    if int(mask.sum().item()) < 16:
        return image
    selected = optical_density[:, mask]
    covariance = torch.cov(selected)
    _, eigvecs = torch.linalg.eigh(covariance)
    plane_basis = eigvecs[:, 1:3]
    projected = plane_basis.t() @ selected
    phi = torch.atan2(projected[1], projected[0])
    low = torch.quantile(phi, 0.01 * alpha)
    high = torch.quantile(phi, 1.0 - 0.01 * alpha)
    first = plane_basis @ torch.stack([torch.cos(low), torch.sin(low)])
    second = plane_basis @ torch.stack([torch.cos(high), torch.sin(high)])
    stains = torch.stack([first, second], dim=1)
    concentration = torch.linalg.lstsq(stains, optical_density).solution
    scale = torch.quantile(concentration, 0.99, dim=1, keepdim=True).clamp(min=1e-6)
    concentration = concentration / scale
    reconstructed = torch.exp(-(stains @ concentration))
    return reconstructed.reshape(3, height, width).clamp(0.0, 1.0)
