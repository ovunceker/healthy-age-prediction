"""ResNet-1D encoder + SIREN decoder — V5 architecture.

Improvements over V4 (plain CNN encoder):
  Residual connections allow deeper encoding (4 stages vs 3 layers)
  without vanishing gradients. Skip connections preserve low-level
  morphological features while deeper layers learn abstract structure.

Architecture:
  Stem  : Conv1d(4→32, k=7) → BN → GELU → MaxPool(2)   650→325
  Stage1: ResBlock(32) × 2                               325
  Stage2: DownBlock(32→64)  + ResBlock(64)  × 2         325→163
  Stage3: DownBlock(64→128) + ResBlock(128) × 2         163→82
  Stage4: DownBlock(128→256) + ResBlock(256) × 1        82→41
  GlobalAvgPool → (B, 256)
  Concat LayerNorm(hrv=4) → 260
  Linear(260→256) → GELU → Dropout → Linear(256→latent_dim)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .siren import SirenDecoder

BEAT_LEN = 650
N_HRV    = 4


def make_time_coords(beat_len: int = BEAT_LEN,
                     device: torch.device | None = None) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, beat_len, device=device).unsqueeze(0)


class ResBlock1D(nn.Module):
    """Two conv layers with identity skip connection."""

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.drop(self.net(x)) + x)


class DownBlock1D(nn.Module):
    """Stride-2 conv halves sequence length and projects to out_ch channels."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_ch),
        )
        self.skip = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=2),
            nn.BatchNorm1d(out_ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.net(x) + self.skip(x))


class ResNet1DEncoder(nn.Module):
    """4-stage residual 1D CNN mapping (mean+std waveforms, HRV) → latent z.

    Input waveforms stacked as (B, 4, beat_len):
      channel 0: mean_ecg  channel 1: std_ecg
      channel 2: mean_bp   channel 3: std_bp
    """

    def __init__(self, beat_len: int = BEAT_LEN, n_hrv: int = N_HRV,
                 latent_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),                       # 650 → 325
        )
        self.stage1 = nn.Sequential(               # 325, ch=32
            ResBlock1D(32),
            ResBlock1D(32),
        )
        self.stage2 = nn.Sequential(               # 325 → 163, ch=64
            DownBlock1D(32, 64),
            ResBlock1D(64),
            ResBlock1D(64),
        )
        self.stage3 = nn.Sequential(               # 163 → 82, ch=128
            DownBlock1D(64, 128),
            ResBlock1D(128),
            ResBlock1D(128),
        )
        self.stage4 = nn.Sequential(               # 82 → 41, ch=256
            DownBlock1D(128, 256),
            ResBlock1D(256),
        )
        self.pool     = nn.AdaptiveAvgPool1d(1)    # → (B, 256, 1)
        self.hrv_norm = nn.LayerNorm(n_hrv)
        self.head = nn.Sequential(
            nn.Linear(256 + n_hrv, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, latent_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, waveforms: torch.Tensor, hrv: torch.Tensor) -> torch.Tensor:
        x = self.stem(waveforms)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).squeeze(-1)               # (B, 256)
        h = self.hrv_norm(hrv)
        return self.head(torch.cat([x, h], dim=-1))


class AutoEncoderDecoderV5(nn.Module):
    """V5: ResNet-1D encoder + SIREN decoder.

    Same interface as AutoEncoderDecoderV4; only the encoder changes.
    """

    def __init__(self, latent_dim: int = 128, hidden_dim: int = 256,
                 n_layers: int = 5, omega_0: float = 5.0,
                 beat_len: int = BEAT_LEN, dropout: float = 0.1,
                 lambda_bp: float = 1.0, n_hrv: int = N_HRV):
        super().__init__()
        self.latent_dim = latent_dim
        self.beat_len   = beat_len
        self.lambda_bp  = lambda_bp

        self.encoder = ResNet1DEncoder(beat_len=beat_len, n_hrv=n_hrv,
                                       latent_dim=latent_dim, dropout=dropout)
        self.decoder = SirenDecoder(latent_dim=latent_dim, hidden_dim=hidden_dim,
                                    n_layers=n_layers, out_channels=2, omega_0=omega_0)
        self.register_buffer("t_coords", make_time_coords(beat_len))

    def _stack_waveforms(self, mean_ecg, std_ecg, mean_bp, std_bp) -> torch.Tensor:
        return torch.stack([mean_ecg, std_ecg, mean_bp, std_bp], dim=1)

    def forward(self, mean_ecg, std_ecg, mean_bp, std_bp, hrv, bp_valid) -> dict:
        B     = mean_ecg.shape[0]
        z     = self.encoder(self._stack_waveforms(mean_ecg, std_ecg, mean_bp, std_bp), hrv)
        t     = self.t_coords.expand(B, -1)
        recon = self.decoder(z, t)

        ecg_loss = F.mse_loss(recon[:, :, 0], mean_ecg)
        bp_loss  = torch.zeros(1, device=mean_ecg.device)
        if bp_valid.any() and self.lambda_bp > 0.0:
            bp_loss = F.mse_loss(recon[bp_valid, :, 1], mean_bp[bp_valid])

        loss = ecg_loss + self.lambda_bp * bp_loss
        return {
            "loss":     loss,
            "ecg_loss": ecg_loss.detach(),
            "bp_loss":  bp_loss.detach(),
            "z":        z.detach(),
            "recon":    recon.detach(),
        }

    def encode(self, mean_ecg, std_ecg, mean_bp, std_bp, hrv) -> torch.Tensor:
        with torch.no_grad():
            return self.encoder(
                self._stack_waveforms(mean_ecg, std_ecg, mean_bp, std_bp), hrv)
