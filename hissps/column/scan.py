from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SelectiveScan(nn.Module):
    def __init__(self, dim: int, state_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        self.x_proj = nn.Linear(dim, 2 * state_dim + 1)
        self.dt_proj = nn.Linear(1, dim)
        ramp = torch.arange(1, state_dim + 1, dtype=torch.float32)
        self.a_log = nn.Parameter(torch.log(ramp).repeat(dim, 1))
        self.d = nn.Parameter(torch.ones(dim))

    def _sweep(self, x: Tensor, delta_a: Tensor, delta_b_x: Tensor, c_in: Tensor) -> Tensor:
        batch, length, dim = x.shape
        state = torch.zeros(batch, dim, self.state_dim, dtype=x.dtype, device=x.device)
        outputs = []
        for t in range(length):
            state = delta_a[:, t] * state + delta_b_x[:, t]
            outputs.append((state * c_in[:, t].unsqueeze(1)).sum(-1))
        return torch.stack(outputs, dim=1)

    def forward(self, x: Tensor) -> Tensor:
        proj = self.x_proj(x)
        b_in = proj[..., : self.state_dim]
        c_in = proj[..., self.state_dim : 2 * self.state_dim]
        dt = proj[..., 2 * self.state_dim : 2 * self.state_dim + 1]
        delta = F.softplus(self.dt_proj(dt))
        a = -torch.exp(self.a_log)
        delta_a = torch.exp(delta.unsqueeze(-1) * a.view(1, 1, self.dim, self.state_dim))
        delta_b_x = delta.unsqueeze(-1) * b_in.unsqueeze(2) * x.unsqueeze(-1)
        y = self._sweep(x, delta_a, delta_b_x, c_in)
        return y + x * self.d.view(1, 1, self.dim)


class SSMBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        state_dim: int,
        conv_kernel: int = 3,
        expand: int = 2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        inner = dim * expand
        self.bidirectional = bidirectional
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * inner)
        self.conv = nn.Conv1d(inner, inner, conv_kernel, padding=conv_kernel - 1, groups=inner)
        self.scan = SelectiveScan(inner, state_dim)
        self.out_proj = nn.Linear(inner, dim)

    def _scan_directional(self, signal: Tensor) -> Tensor:
        if not self.bidirectional:
            single: Tensor = self.scan(signal)
            return single
        forward: Tensor = self.scan(signal)
        backward: Tensor = torch.flip(self.scan(torch.flip(signal, dims=[1])), dims=[1])
        combined: Tensor = 0.5 * (forward + backward)
        return combined

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        normed = self.norm(x)
        gate_in, branch = self.in_proj(normed).chunk(2, dim=-1)
        local = self.conv(gate_in.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        activated = F.silu(local)
        scanned = self._scan_directional(activated)
        gated = scanned * F.silu(branch)
        projected: Tensor = self.out_proj(gated)
        return residual + projected
