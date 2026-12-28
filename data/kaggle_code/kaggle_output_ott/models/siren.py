"""SIREN (Sinusoidal Representation Network) decoder for ECG beat reconstruction."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class SirenLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int,
                 omega_0: float = 30.0, is_first: bool = False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1.0 / in_features, 1.0 / in_features)
            else:
                bound = math.sqrt(6.0 / in_features) / omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SirenDecoder(nn.Module):
    def __init__(self, latent_dim: int = 128, hidden_dim: int = 256,
                 n_layers: int = 5, out_channels: int = 1, omega_0: float = 5.0):
        super().__init__()
        in_dim = 1 + latent_dim
        layers: list[nn.Module] = [
            SirenLayer(in_dim, hidden_dim, omega_0=omega_0, is_first=True)
        ]
        for _ in range(n_layers - 1):
            layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0=omega_0))
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, out_channels)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B, T = t.shape
        t_in = t.unsqueeze(-1)
        z_in = z.unsqueeze(1).expand(B, T, -1)
        x = torch.cat([t_in, z_in], dim=-1)
        x = self.net(x.reshape(B * T, -1))
        return self.head(x).reshape(B, T, -1)
