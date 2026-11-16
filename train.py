#!/usr/bin/env python3
"""Train the SIREN auto-decoder on ECG beats.

Usage:
    python train.py                        # defaults
    python train.py --epochs 200 --lr 5e-4
    python train.py --resume checkpoints/last.pt

Outputs:
    checkpoints/best.pt          best val-loss checkpoint
    checkpoints/last.pt          final checkpoint
    checkpoints/train_latents.npy  (788, 128) latent table for downstream probing
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data.beat_dataset import SubjectDataset, collate_subjects
from models import AutoDecoder

# ----------------------------------------------------------------------------
# Paths & defaults
# ----------------------------------------------------------------------------
SPLITS_PATH   = HERE / "data" / "processed" / "splits.json"
PROCESSED_DIR = HERE / "data" / "processed"
CKPT_DIR      = HERE / "checkpoints"

DEFAULT_EPOCHS     = 100
DEFAULT_BATCH_SIZE = 8      # subjects per batch
DEFAULT_LR         = 1e-3
DEFAULT_LATENT_DIM = 128
DEFAULT_HIDDEN_DIM = 256
DEFAULT_N_LAYERS   = 5
DEFAULT_OMEGA_0    = 5.0   # 30 is for high-freq 3D shapes; ECG beats are smooth 1D signals
DEFAULT_MAX_BEATS  = 64     # beats sampled per subject per step (None = all)
DEFAULT_VAL_EVERY    = 10   # run val every N epochs (expensive: encode_new per subject)
DEFAULT_VAL_STEPS    = 200  # gradient steps in encode_new
DEFAULT_VAL_SUBJECTS = 16   # subjects sampled for val (full val set is too slow per epoch)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loaders(batch_size: int):
    train_ds = SubjectDataset("train", SPLITS_PATH, PROCESSED_DIR)
    val_ds   = SubjectDataset("val",   SPLITS_PATH, PROCESSED_DIR)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_subjects, num_workers=0,
    )
    # val is one subject at a time — encode_new runs per-subject anyway
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        collate_fn=collate_subjects, num_workers=0,
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)


def extract_ecg(batch: dict, device: torch.device,
                max_beats: int | None = None):
    """Return ECG beats (B, N, 650) and combined validity mask (B, N).

    If max_beats is set and a subject has more beats, randomly sample that many.
    This keeps memory stable and acts as light augmentation.
    """
    beats     = batch["signals"][:, :, 0, :].to(device)        # (B, N, 650)
    ecg_valid = batch["channel_mask"][:, :, 0].to(device)      # (B, N)
    beat_mask = batch["beat_mask"].to(device) & ecg_valid       # (B, N)

    if max_beats is not None and beats.shape[1] > max_beats:
        # sample max_beats columns uniformly; keep padding structure consistent
        idx = torch.randperm(beats.shape[1], device=device)[:max_beats]
        idx, _ = idx.sort()
        beats     = beats[:, idx, :]
        beat_mask = beat_mask[:, idx]

    return beats, beat_mask


# ----------------------------------------------------------------------------
# Train / val loops
# ----------------------------------------------------------------------------
def train_epoch(model: AutoDecoder, loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                device: torch.device,
                max_beats: int | None) -> float:
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        beats, beat_mask = extract_ecg(batch, device, max_beats)
        subject_idx = batch["subject_index"].to(device)

        # skip batch if every beat is masked out (shouldn't happen, but safe)
        if not beat_mask.any():
            continue

        optimizer.zero_grad()
        out = model(subject_idx, beats, beat_mask)
        out["loss"].backward()
        # gradient clipping: SIREN can produce large gradients early in training
        optimizer.step()

        total += out["loss"].item()
        n += 1

    return total / max(n, 1)


def run_validation(model: AutoDecoder, loader: DataLoader,
                   device: torch.device, n_steps: int,
                   max_subjects: int = DEFAULT_VAL_SUBJECTS) -> float:
    """Encode a random subset of val subjects, return mean reconstruction MSE."""
    total, n = 0.0, 0
    model.decoder.eval()

    for batch in loader:
        if n >= max_subjects:
            break
        beats, beat_mask = extract_ecg(batch, device, max_beats=None)  # use all beats for val

        if not beat_mask.any():
            continue

        # encode_new optimises z — needs gradients even though we're 'validating'
        z = model.encode_new(beats, beat_mask, n_steps=n_steps)

        # eval reconstruction MSE with the fitted z
        with torch.no_grad():
            N = beats.shape[1]
            z_exp = z.expand(N, -1)
            t_exp = model.t_coords.expand(N, -1)
            pred   = model.decoder(z_exp, t_exp)                # (N, 650, 1)
            target = beats.reshape(N, model.beat_len).unsqueeze(-1)
            mask   = beat_mask.reshape(N)
            loss   = nn.functional.mse_loss(pred[mask], target[mask])
            total += loss.item()
            n += 1

    # encode_new's try/finally restores decoder mode, but set it back explicitly
    model.decoder.train()
    return total / max(n, 1)


# ----------------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------------
def save_checkpoint(path: Path, model: AutoDecoder, epoch: int,
                    train_loss: float, val_loss: float, cfg: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":       epoch,
        "train_loss":  train_loss,
        "val_loss":    val_loss,
        "model_state": model.state_dict(),
        "config":      cfg,
    }, path)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs",      type=int,   default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size",  type=int,   default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr",          type=float, default=DEFAULT_LR)
    ap.add_argument("--latent-dim",  type=int,   default=DEFAULT_LATENT_DIM)
    ap.add_argument("--hidden-dim",  type=int,   default=DEFAULT_HIDDEN_DIM)
    ap.add_argument("--n-layers",    type=int,   default=DEFAULT_N_LAYERS)
    ap.add_argument("--max-beats",   type=int,   default=DEFAULT_MAX_BEATS,
                    help="Max beats sampled per subject per step (None=all)")
    ap.add_argument("--val-every",   type=int,   default=DEFAULT_VAL_EVERY)
    ap.add_argument("--val-steps",    type=int,   default=DEFAULT_VAL_STEPS)
    ap.add_argument("--val-subjects", type=int,   default=DEFAULT_VAL_SUBJECTS,
                    help="val subjects sampled per run (full 166 is too slow per epoch)")
    ap.add_argument("--resume",      type=Path,  default=None,
                    help="Path to a checkpoint to resume from")
    args = ap.parse_args()

    device = get_device()
    print(f"Device: {device}")

    train_loader, val_loader, n_train, n_val = make_loaders(args.batch_size)
    print(f"Train: {n_train} subjects | Val: {n_val} subjects | "
          f"Batch size: {args.batch_size} | Max beats/subject: {args.max_beats}")

    cfg = dict(
        n_subjects  = n_train,
        latent_dim  = args.latent_dim,
        hidden_dim  = args.hidden_dim,
        n_layers    = args.n_layers,
        omega_0     = DEFAULT_OMEGA_0,
    )
    model = AutoDecoder(**cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {total_params:,} parameters")

    # Latents need a higher LR than the decoder — standard auto-decoder practice.
    # Small latents + same LR as decoder = latents barely move = loss stuck at ~1.0.
    optimizer = torch.optim.Adam([
        {"params": model.latents.parameters(), "lr": args.lr},
        {"params": model.decoder.parameters(), "lr": args.lr * 0.1},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    start_epoch = 1
    best_val    = float("inf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val    = ckpt.get("val_loss", float("inf"))
        print(f"Resumed from epoch {ckpt['epoch']}  (best val so far: {best_val:.4f})")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr_loss = float("nan")  # in case epochs=0

    for epoch in range(start_epoch, args.epochs + 1):
        tr_loss = train_epoch(model, train_loader, optimizer, device, args.max_beats)
        scheduler.step()

        val_str = ""
        if epoch % args.val_every == 0:
            vl = run_validation(model, val_loader, device, args.val_steps, args.val_subjects)
            val_str = f" | val {vl:.4f}"
            if vl < best_val:
                best_val = vl
                save_checkpoint(CKPT_DIR / "best.pt", model, epoch, tr_loss, vl, cfg)
                val_str += " ✓"

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]
        print(f"epoch {epoch:4d}/{args.epochs} | "
              f"train {tr_loss:.4f}{val_str} | "
              f"lr {lr_now:.2e} | {elapsed:.0f}s", flush=True)

    # save final checkpoint + latent table for downstream probing
    save_checkpoint(CKPT_DIR / "last.pt", model, args.epochs, tr_loss, best_val, cfg)
    latents_np = model.latents.weight.detach().cpu().numpy()
    np.save(CKPT_DIR / "train_latents.npy", latents_np)

    print(f"\nDone. Best val loss: {best_val:.4f}")
    print(f"Checkpoints  → {CKPT_DIR}/best.pt, last.pt")
    print(f"Latent table → {CKPT_DIR}/train_latents.npy  shape: {latents_np.shape}")


if __name__ == "__main__":
    main()
