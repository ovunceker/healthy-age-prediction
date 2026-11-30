"""CNN encoder + SIREN decoder — V4 architecture.

Improvements over V3 (AutoEncoderDecoder in autodecoder.py):
  1. Encoder input: mean+std per channel (beat-to-beat variability added)
  2. 4 time-domain HRV features (mean_rr, sdnn, rmssd, pnn50) fused after CNN
  3. 1D-CNN encoder instead of flat MLP (preserves temporal morphology)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .siren import SirenDecoder

BEAT_LEN = 650
N_HRV    = 4   # mean_rr_ms, sdnn_ms, rmssd_ms, pnn50


def make_time_coords(beat_len: int = BEAT_LEN,
                     device: torch.device | None = None) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, beat_len, device=device).unsqueeze(0)


class CNNEncoder(nn.Module):
    """1D-CNN mapping (mean+std waveforms, HRV scalars) → latent z.

    Input waveforms are stacked as (B, 4, beat_len):
      channel 0: mean_ecg
      channel 1: std_ecg
      channel 2: mean_bp
      channel 3: std_bp
    HRV features (B, n_hrv) are fused after global pooling via LayerNorm + concat.

    Architecture:
      Conv(4→32, k=7) → MaxPool(2) →     # 650→325
      Conv(32→64, k=5) → MaxPool(2) →    # 325→162
      Conv(64→128, k=3) → GlobalAvgPool  # 162→1
      Flatten → 128
      Concat LayerNorm(hrv) → 128+n_hrv
      Linear(→256) → GELU → Dropout → Linear(→latent_dim)
    """

    def __init__(self, beat_len: int = BEAT_LEN, n_hrv: int = N_HRV,
                 latent_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, 32, kernel_size=7, padding=3),
            nn.GELU(),
            nn.MaxPool1d(2),               # 650 → 325
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.MaxPool1d(2),               # 325 → 162
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Global average pool (output=1) avoids MPS divisibility constraints
        self.global_pool = nn.AdaptiveAvgPool1d(1)   # any length → (B, 128, 1)
        cnn_flat = 128
        self.hrv_norm = nn.LayerNorm(n_hrv)
        self.head = nn.Sequential(
            nn.Linear(cnn_flat + n_hrv, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, latent_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, waveforms: torch.Tensor, hrv: torch.Tensor) -> torch.Tensor:
        """
        waveforms : (B, 4, beat_len)
        hrv       : (B, n_hrv)
        returns   : (B, latent_dim)
        """
        x = self.global_pool(self.conv(waveforms)).squeeze(-1)  # (B, 128)
        h = self.hrv_norm(hrv)                                  # (B, n_hrv)
        return self.head(torch.cat([x, h], dim=-1))


class AutoEncoderDecoderV4(nn.Module):
    """V4: CNN encoder + SIREN decoder for ECG/BP reconstruction.

    forward() inputs
    ----------------
    mean_ecg : (B, beat_len) float  — per-subject mean ECG beat (z-normalised)
    std_ecg  : (B, beat_len) float  — per-subject std  ECG beat; zeros if n<=1
    mean_bp  : (B, beat_len) float  — per-subject mean BP  beat; zeros if unavailable
    std_bp   : (B, beat_len) float  — per-subject std  BP  beat; zeros if unavailable
    hrv      : (B, n_hrv)   float  — HRV features from rpeak_idx
    bp_valid : (B,)          bool   — True where mean_bp contains real data

    forward() returns dict
    ----------------------
    loss     : scalar  ECG_MSE + lambda_bp * BP_MSE
    ecg_loss : scalar  (detached)
    bp_loss  : scalar  (detached; 0 if no valid subjects)
    z        : (B, latent_dim)   latent codes (detached)
    recon    : (B, beat_len, 2) reconstructed  [:,:,0]=ECG  [:,:,1]=BP (detached)
    """

    def __init__(self, latent_dim: int = 128, hidden_dim: int = 256,
                 n_layers: int = 5, omega_0: float = 5.0,
                 beat_len: int = BEAT_LEN, dropout: float = 0.1,
                 lambda_bp: float = 1.0, n_hrv: int = N_HRV):
        super().__init__()
        self.latent_dim = latent_dim
        self.beat_len   = beat_len
        self.lambda_bp  = lambda_bp

        self.encoder = CNNEncoder(beat_len=beat_len, n_hrv=n_hrv,
                                  latent_dim=latent_dim, dropout=dropout)
        self.decoder = SirenDecoder(latent_dim=latent_dim, hidden_dim=hidden_dim,
                                    n_layers=n_layers, out_channels=2, omega_0=omega_0)
        self.register_buffer("t_coords", make_time_coords(beat_len))

    def _stack_waveforms(self, mean_ecg, std_ecg, mean_bp, std_bp) -> torch.Tensor:
        return torch.stack([mean_ecg, std_ecg, mean_bp, std_bp], dim=1)  # (B,4,T)

    def forward(self, mean_ecg: torch.Tensor, std_ecg: torch.Tensor,
                mean_bp: torch.Tensor, std_bp: torch.Tensor,
                hrv: torch.Tensor, bp_valid: torch.Tensor) -> dict:
        B     = mean_ecg.shape[0]
        z     = self.encoder(self._stack_waveforms(mean_ecg, std_ecg, mean_bp, std_bp), hrv)
        t     = self.t_coords.expand(B, -1)
        recon = self.decoder(z, t)                        # (B, beat_len, 2)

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

    def encode(self, mean_ecg: torch.Tensor, std_ecg: torch.Tensor,
               mean_bp: torch.Tensor, std_bp: torch.Tensor,
               hrv: torch.Tensor) -> torch.Tensor:
        """Single forward pass; no optimisation loop."""
        with torch.no_grad():
            return self.encoder(
                self._stack_waveforms(mean_ecg, std_ecg, mean_bp, std_bp), hrv)
