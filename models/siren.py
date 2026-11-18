"""SIREN (Sinusoidal Representation Network) decoder for ECG beat reconstruction."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class SirenLayer(nn.Module):
    """Single SIREN layer: linear + sin activation with variance-preserving init."""

    def __init__(self, in_features: int, out_features: int,
                 omega_0: float = 30.0, is_first: bool = False):
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_features, out_features)
        with torch.no_grad():
            if is_first:
                # Input layer: uniform in [-1/n, 1/n] so sin(omega_0 * wx) covers [-pi, pi]
                self.linear.weight.uniform_(-1.0 / in_features, 1.0 / in_features)
            else:
                # Hidden layers: preserve signal variance through sin
                bound = math.sqrt(6.0 / in_features) / omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class SirenDecoder(nn.Module):
    """Maps (latent_code, time_coords) -> signal values.

    Takes z (B, latent_dim) and t (B, T) normalized in [-1, 1],
    returns reconstructed signal (B, T, out_channels).
    """

    def __init__(self, latent_dim: int = 128, hidden_dim: int = 256,
                 n_layers: int = 5, out_channels: int = 1, omega_0: float = 5.0):
        super().__init__()
        in_dim = 1 + latent_dim   # time coord + latent concatenated
        layers: list[nn.Module] = [
            SirenLayer(in_dim, hidden_dim, omega_0=omega_0, is_first=True)
        ]
        for _ in range(n_layers - 1):
            layers.append(SirenLayer(hidden_dim, hidden_dim, omega_0=omega_0))
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, out_channels)

    def forward(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        z : (B, latent_dim)
        t : (B, T)
        returns (B, T, out_channels)
        """
        B, T = t.shape
        t_in = t.unsqueeze(-1)                         # (B, T, 1)
        z_in = z.unsqueeze(1).expand(B, T, -1)         # (B, T, latent_dim)
        x = torch.cat([t_in, z_in], dim=-1)            # (B, T, 1+latent_dim)
        x = self.net(x.reshape(B * T, -1))             # (B*T, hidden_dim)
        return self.head(x).reshape(B, T, -1)          # (B, T, out_channels)
