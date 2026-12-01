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


class BeatBackbone(nn.Module):
    def __init__(self, embed_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.stage1 = nn.Sequential(ResBlock1D(32), ResBlock1D(32))
        self.stage2 = nn.Sequential(DownBlock1D(32, 64), ResBlock1D(64), ResBlock1D(64))
        self.stage3 = nn.Sequential(DownBlock1D(64, 128), ResBlock1D(128), ResBlock1D(128))
        self.stage4 = nn.Sequential(DownBlock1D(128, 256), ResBlock1D(256))
        self.pool   = nn.AdaptiveAvgPool1d(1)
        self.proj   = nn.Linear(256, embed_dim) if embed_dim != 256 else nn.Identity()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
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
        return self.proj(self.pool(x).squeeze(-1))


class AttentionPool(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.score = nn.Linear(embed_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        scores  = self.score(h).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        return (weights.unsqueeze(-1) * h).sum(dim=1)


class BeatSequenceEncoder(nn.Module):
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
        h      = self.backbone(beats.view(B * K, C, L))
        h      = h.view(B, K, -1)
        pooled = self.attn_pool(h)
        return self.head(torch.cat([pooled, self.hrv_norm(hrv)], dim=-1))


class AutoEncoderDecoderV7(nn.Module):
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
        self.register_buffer('t_coords', make_time_coords(beat_len))

    def forward(self, beats: torch.Tensor, hrv: torch.Tensor,
                bp_valid_beats: torch.Tensor) -> dict:
        B, K, C, L = beats.shape
        z     = self.encoder(beats, hrv)
        z_rep = z.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
        t     = self.t_coords.expand(B * K, -1)
        recon = self.decoder(z_rep, t)
        recon = recon.view(B, K, L, 2)
        target = beats.permute(0, 1, 3, 2)
        ecg_loss = F.mse_loss(recon[:, :, :, 0], target[:, :, :, 0])
        bp_loss = torch.zeros(1, device=beats.device)
        if bp_valid_beats.any() and self.lambda_bp > 0.0:
            recon_bp  = recon[bp_valid_beats]
            target_bp = target[bp_valid_beats]
            bp_loss   = F.mse_loss(recon_bp[:, :, 1], target_bp[:, :, 1])
        loss = ecg_loss + self.lambda_bp * bp_loss
        return {'loss': loss, 'ecg_loss': ecg_loss.detach(),
                'bp_loss': bp_loss.detach(), 'z': z.detach()}

    def encode(self, beats: torch.Tensor, hrv: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.encoder(beats, hrv)
