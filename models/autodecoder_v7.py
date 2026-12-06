"""Beat-sequence encoder + SIREN decoder — V7 architecture.

Improvement over V5 (mean+std waveform input):
  Instead of summarising a subject's beats as (mean, std) waveforms, the
  encoder receives K individual beats and uses attention pooling to aggregate
  them. This lets the model see the full beat distribution, capture outliers,
  and learn morphology changes — information that mean+std cannot convey.

Architecture:
  BeatBackbone (shared per-beat ResNet-1D, 2-channel ECG+BP):
    Stem  : Conv1d(2→32, k=7) → BN → GELU → MaxPool(2)   650→325
    Stage1: ResBlock(32) × 2                               325
    Stage2: DownBlock(32→64)  + ResBlock(64)  × 2         325→163
    Stage3: DownBlock(64→128) + ResBlock(128) × 2         163→82
    Stage4: DownBlock(128→256) + ResBlock(256)             82→41
    GlobalAvgPool → (B·K, 256)

  AttentionPool:
    score_i = Linear(256→1)(h_i)
    weights = softmax(scores)
    pooled  = Σ weight_i · h_i            → (B, 256)

  HRV fusion (same as V5):
    concat(pooled, LayerNorm(hrv=4)) → 260
    Linear(260→256) → GELU → Dropout → Linear(256→latent_dim)

  Decoder (same SirenDecoder):
    Latent repeated K times → reconstruct each of K individual beats
    Loss = mean ECG MSE over K beats  +  λ_bp × BP MSE on valid beats
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .siren import SirenDecoder

BEAT_LEN = 650
N_HRV    = 4   # time-domain HRV features (same as v5)


def make_time_coords(beat_len: int = BEAT_LEN,
                     device: torch.device | None = None) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, beat_len, device=device).unsqueeze(0)


# ---------------------------------------------------------------------------
# Building blocks (identical to V5 so checkpoints are architecturally familiar)
# ---------------------------------------------------------------------------

class ResBlock1D(nn.Module):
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


# ---------------------------------------------------------------------------
# Per-beat feature extractor
# ---------------------------------------------------------------------------

class BeatBackbone(nn.Module):
    """Shared ResNet-1D that maps one (2, beat_len) beat → 256-dim embedding."""

    def __init__(self, embed_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),                       # 650 → 325
        )
        self.stage1 = nn.Sequential(ResBlock1D(32), ResBlock1D(32))
        self.stage2 = nn.Sequential(DownBlock1D(32, 64), ResBlock1D(64), ResBlock1D(64))
        self.stage3 = nn.Sequential(DownBlock1D(64, 128), ResBlock1D(128), ResBlock1D(128))
        self.stage4 = nn.Sequential(DownBlock1D(128, 256), ResBlock1D(256))
        self.pool   = nn.AdaptiveAvgPool1d(1)
        # optional projection if embed_dim != 256
        self.proj   = nn.Linear(256, embed_dim) if embed_dim != 256 else nn.Identity()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.proj(self.pool(x).squeeze(-1))  # (B, embed_dim)


# ---------------------------------------------------------------------------
# Attention pooling
# ---------------------------------------------------------------------------

class AttentionPool(nn.Module):
    """Soft attention over K beat embeddings → single embedding.

    score_i  = Linear(D→1)(h_i)   (learned query)
    weights  = softmax(scores)
    out      = Σ weight_i · h_i
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.score = nn.Linear(embed_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, K, D)
        scores  = self.score(h).squeeze(-1)         # (B, K)
        weights = F.softmax(scores, dim=-1)          # (B, K)
        return (weights.unsqueeze(-1) * h).sum(dim=1)  # (B, D)


# ---------------------------------------------------------------------------
# Full encoder
# ---------------------------------------------------------------------------

class BeatSequenceEncoder(nn.Module):
    """Encodes K individual beats + HRV scalars → latent z."""

    def __init__(self, embed_dim: int = 256, n_hrv: int = N_HRV,
                 latent_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.backbone  = BeatBackbone(embed_dim=embed_dim, dropout=dropout)
        self.attn_pool = AttentionPool(embed_dim)
        self.hrv_norm  = nn.LayerNorm(n_hrv)
        self.head = nn.Sequential(
            nn.Linear(embed_dim + n_hrv, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, latent_dim),
        )

    def forward(self, beats: torch.Tensor, hrv: torch.Tensor) -> torch.Tensor:
        B, K, C, L = beats.shape
        h      = self.backbone(beats.view(B * K, C, L))  # (B·K, D)
        h      = h.view(B, K, -1)                        # (B, K, D)
        pooled = self.attn_pool(h)                       # (B, D)
        return self.head(torch.cat([pooled, self.hrv_norm(hrv)], dim=-1))


# ---------------------------------------------------------------------------
# Full auto-encoder/decoder
# ---------------------------------------------------------------------------

class AutoEncoderDecoderV7(nn.Module):
    """V7: BeatSequenceEncoder (attention over K individual beats) + SIREN decoder.

    Forward receives K individual beats per subject and reconstructs each of
    them from the shared latent. This gives stronger gradients than the mean
    beat used in V4/V5 and forces the latent to capture beat-level variation.
    """

    def __init__(self, latent_dim: int = 256, hidden_dim: int = 256,
                 n_layers: int = 5, omega_0: float = 5.0,
                 beat_len: int = BEAT_LEN, embed_dim: int = 256,
                 dropout: float = 0.1, lambda_bp: float = 1.0,
                 n_hrv: int = N_HRV):
        super().__init__()
        self.latent_dim = latent_dim
        self.beat_len   = beat_len
        self.lambda_bp  = lambda_bp

        self.encoder = BeatSequenceEncoder(embed_dim=embed_dim, n_hrv=n_hrv,
                                           latent_dim=latent_dim, dropout=dropout)
        self.decoder = SirenDecoder(latent_dim=latent_dim, hidden_dim=hidden_dim,
                                    n_layers=n_layers, out_channels=2, omega_0=omega_0)
        self.register_buffer("t_coords", make_time_coords(beat_len))

    def forward(self, beats: torch.Tensor, hrv: torch.Tensor,
                bp_valid_beats: torch.Tensor) -> dict:
        """
        beats          (B, K, 2, beat_len)  — K individual beats per subject
        hrv            (B, N_HRV)
        bp_valid_beats (B, K) bool          — which beats have valid BP
        """
        B, K, C, L = beats.shape

        z = self.encoder(beats, hrv)                                  # (B, D)

        # Decode each of the K beats from the shared latent
        z_rep = z.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)  # (B·K, D)
        t     = self.t_coords.expand(B * K, -1)                      # (B·K, L)
        recon = self.decoder(z_rep, t)                                # (B·K, L, 2)
        recon = recon.view(B, K, L, 2)

        # target: beats (B, K, 2, L) → (B, K, L, 2)
        target = beats.permute(0, 1, 3, 2)

        ecg_loss = F.mse_loss(recon[:, :, :, 0], target[:, :, :, 0])

        bp_loss = torch.zeros(1, device=beats.device)
        if bp_valid_beats.any() and self.lambda_bp > 0.0:
            recon_bp  = recon[bp_valid_beats]       # (n_valid, L, 2)
            target_bp = target[bp_valid_beats]
            bp_loss   = F.mse_loss(recon_bp[:, :, 1], target_bp[:, :, 1])

        loss = ecg_loss + self.lambda_bp * bp_loss
        return {
            "loss":     loss,
            "ecg_loss": ecg_loss.detach(),
            "bp_loss":  bp_loss.detach(),
            "z":        z.detach(),
        }

    def encode(self, beats: torch.Tensor, hrv: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.encoder(beats, hrv)
