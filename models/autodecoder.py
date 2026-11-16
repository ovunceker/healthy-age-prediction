"""Auto-decoder: per-subject latent table + shared SIREN decoder."""
from __future__ import annotations

import torch
import torch.nn as nn

from .siren import SirenDecoder

BEAT_LEN = 650  # PRE(250) + POST(400), matches run_full_segmentation.py


def make_time_coords(beat_len: int = BEAT_LEN,
                     device: torch.device | None = None) -> torch.Tensor:
    """Time coords in [-1, 1] for one beat window, shape (1, beat_len)."""
    return torch.linspace(-1.0, 1.0, beat_len, device=device).unsqueeze(0)


class AutoDecoder(nn.Module):
    """Per-subject latent table + shared SIREN decoder.

    Training: optimise both the latent table (indexed by split position, not
    subject ID string) and the decoder weights together.

    Held-out inference: freeze the decoder, run a few gradient steps on a
    fresh latent initialised to zero — the standard auto-decoder protocol.
    """

    def __init__(self, n_subjects: int, latent_dim: int = 128,
                 hidden_dim: int = 256, n_layers: int = 5,
                 out_channels: int = 1, omega_0: float = 5.0,
                 beat_len: int = BEAT_LEN):
        super().__init__()
        self.latent_dim = latent_dim
        self.beat_len = beat_len
        self.out_channels = out_channels

        self.latents = nn.Embedding(n_subjects, latent_dim)
        nn.init.normal_(self.latents.weight, mean=0.0, std=0.1)

        self.decoder = SirenDecoder(
            latent_dim=latent_dim, hidden_dim=hidden_dim,
            n_layers=n_layers, out_channels=out_channels, omega_0=omega_0,
        )
        self.register_buffer("t_coords", make_time_coords(beat_len))

    # ------------------------------------------------------------------
    # Core forward — called once per subject-batch step
    # ------------------------------------------------------------------
    def forward(self, subject_idx: torch.Tensor,
                beats: torch.Tensor,
                beat_mask: torch.Tensor) -> dict:
        """Reconstruct beats and return MSE loss.

        subject_idx : (B,)              — train-split position (int)
        beats       : (B, N, beat_len)  — z-normalised ECG beats (padded)
        beat_mask   : (B, N)            — True for real beats, False for padding

        Returns dict:
          'loss' : scalar MSE over real beats only
          'z'    : (B, latent_dim) latent codes (detached for logging)
          'recon': (B, beat_len, out_channels) reconstruction from each subject's z
        """
        B = subject_idx.shape[0]
        z = self.latents(subject_idx)                          # (B, latent_dim)
        t = self.t_coords.expand(B, -1)                       # (B, beat_len)

        # --- reconstruction loss over all real beats ---
        # Expand z to match every beat: (B, N, latent_dim) -> (B*N, latent_dim)
        N = beats.shape[1]
        z_exp = z.unsqueeze(1).expand(B, N, -1).reshape(B * N, -1)
        t_exp = self.t_coords.expand(B * N, -1)               # (B*N, beat_len)
        pred = self.decoder(z_exp, t_exp)                      # (B*N, beat_len, out_ch)
        target = beats.reshape(B * N, self.beat_len).unsqueeze(-1)  # (B*N, beat_len, 1)

        # Mask out padding beats before averaging
        mask_flat = beat_mask.reshape(B * N)                   # (B*N,)
        loss = nn.functional.mse_loss(
            pred[mask_flat], target[mask_flat]
        )

        # Single reconstruction per subject for visualisation / val logging
        # no_grad: this pass is for logging only, not backprop
        with torch.no_grad():
            recon = self.decoder(z, t)                         # (B, beat_len, out_ch)

        return {"loss": loss, "z": z.detach(), "recon": recon}

    # ------------------------------------------------------------------
    # Held-out latent optimisation (val / test)
    # ------------------------------------------------------------------
    def encode_new(self, beats: torch.Tensor, beat_mask: torch.Tensor,
                   n_steps: int = 200, lr: float = 1e-2) -> torch.Tensor:
        """Find best latent for a subject not in the training table.

        Freezes the decoder; optimises a fresh z from zero via gradient descent.
        beats     : (1, N, beat_len)
        beat_mask : (1, N)
        Returns   : (1, latent_dim)
        """
        z = nn.Parameter(torch.zeros(1, self.latent_dim, device=self.t_coords.device))
        opt = torch.optim.Adam([z], lr=lr)
        was_training = self.decoder.training
        self.decoder.eval()
        try:
            for _ in range(n_steps):
                opt.zero_grad()
                N = beats.shape[1]
                z_exp = z.expand(N, -1)                        # (N, latent_dim)
                t_exp = self.t_coords.expand(N, -1)
                pred = self.decoder(z_exp, t_exp)              # (N, beat_len, out_ch)
                target = beats.reshape(N, self.beat_len).unsqueeze(-1)
                mask = beat_mask.reshape(N)
                loss = nn.functional.mse_loss(pred[mask], target[mask])
                loss.backward()
                opt.step()
        finally:
            self.decoder.train(was_training)                   # always restore mode
        return z.detach()
