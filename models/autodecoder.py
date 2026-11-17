"""MLP encoder + SIREN decoder for joint ECG/BP reconstruction.

Architecture
------------
  Encoder : MLP   (mean_ecg ‖ mean_bp) → z   [one forward pass, no optimisation loop]
  Decoder : SIREN z + t_coords → (ecg_recon, bp_recon)

Key properties vs. the original auto-decoder
---------------------------------------------
* All subjects (train / val / test) go through the same encoder — no train/test
  latent distribution mismatch.
* Input is the per-subject mean beat, which gives identical gradients to training
  on all individual beats (bias-variance decomposition; verified numerically).
* BP reconstruction adds supervision from a physiologically meaningful signal
  (arterial-stiffness waveform shape encodes age).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .siren import SirenDecoder

BEAT_LEN = 650  # PRE(250 ms) + POST(400 ms) @ 1000 Hz


def make_time_coords(beat_len: int = BEAT_LEN,
                     device: torch.device | None = None) -> torch.Tensor:
    """[-1, 1] time grid for one beat window, shape (1, beat_len)."""
    return torch.linspace(-1.0, 1.0, beat_len, device=device).unsqueeze(0)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class MLPEncoder(nn.Module):
    """Maps (mean_ecg ‖ mean_bp) → latent z.

    Parameters
    ----------
    beat_len   : samples per beat window (default 650)
    latent_dim : output dimensionality
    dropout    : applied after each hidden activation
    """

    def __init__(self, beat_len: int = BEAT_LEN, latent_dim: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        in_dim = 2 * beat_len           # ECG (650) + BP (650) concatenated
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, latent_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, mean_ecg: torch.Tensor,
                mean_bp: torch.Tensor) -> torch.Tensor:
        """
        mean_ecg : (B, beat_len)
        mean_bp  : (B, beat_len)  — zeros where subject has no valid BP
        Returns  : (B, latent_dim)
        """
        return self.net(torch.cat([mean_ecg, mean_bp], dim=-1))


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class AutoEncoderDecoder(nn.Module):
    """Encoder-decoder for ECG + BP beat reconstruction.

    forward() inputs
    ----------------
    mean_ecg : (B, beat_len) float  — per-subject mean ECG beat (z-normalised)
    mean_bp  : (B, beat_len) float  — per-subject mean BP  beat; zeros if unavailable
    bp_valid : (B,)          bool   — True where mean_bp contains real data

    forward() returns dict
    ----------------------
    loss     : scalar  ECG_MSE + lambda_bp * BP_MSE  (BP term only over valid subjects)
    ecg_loss : scalar  ECG reconstruction MSE (detached)
    bp_loss  : scalar  BP  reconstruction MSE (detached; 0 if no valid subjects)
    z        : (B, latent_dim)   latent codes (detached)
    recon    : (B, beat_len, 2) reconstructed channels  [:,:,0]=ECG  [:,:,1]=BP
    """

    def __init__(self, latent_dim: int = 128, hidden_dim: int = 256,
                 n_layers: int = 5, omega_0: float = 5.0,
                 beat_len: int = BEAT_LEN, dropout: float = 0.1,
                 lambda_bp: float = 1.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.beat_len   = beat_len
        self.lambda_bp  = lambda_bp

        self.encoder = MLPEncoder(beat_len=beat_len, latent_dim=latent_dim,
                                  dropout=dropout)
        self.decoder = SirenDecoder(latent_dim=latent_dim, hidden_dim=hidden_dim,
                                    n_layers=n_layers, out_channels=2, omega_0=omega_0)
        self.register_buffer("t_coords", make_time_coords(beat_len))

    # ------------------------------------------------------------------
    def forward(self, mean_ecg: torch.Tensor, mean_bp: torch.Tensor,
                bp_valid: torch.Tensor) -> dict:
        B  = mean_ecg.shape[0]
        z  = self.encoder(mean_ecg, mean_bp)                # (B, latent_dim)
        t  = self.t_coords.expand(B, -1)                   # (B, beat_len)
        recon = self.decoder(z, t)                          # (B, beat_len, 2)

        ecg_loss = F.mse_loss(recon[:, :, 0], mean_ecg)

        bp_loss = torch.zeros(1, device=mean_ecg.device)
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

    # ------------------------------------------------------------------
    def encode(self, mean_ecg: torch.Tensor,
               mean_bp: torch.Tensor) -> torch.Tensor:
        """Encode subjects to latent — single forward pass.

        Replaces the old encode_new() optimisation loop entirely.
        mean_ecg : (B, beat_len)
        mean_bp  : (B, beat_len)
        Returns  : (B, latent_dim)
        """
        with torch.no_grad():
            return self.encoder(mean_ecg, mean_bp)
