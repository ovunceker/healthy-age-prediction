#!/usr/bin/env python3
"""Train the encoder-decoder on mean ECG + BP beats.

Each subject is represented by their per-subject mean beat (one ECG + one BP
waveform, each 650 samples).  The encoder maps (mean_ecg || mean_bp) -> z in a
single forward pass; the SIREN decoder reconstructs both channels from z.

Usage:
    python training/train_v2.py                        # defaults
    python training/train_v2.py --epochs 300 --lr 1e-3
    python training/train_v2.py --resume checkpoints/last.pt

Outputs (all under --ckpt-dir, default checkpoints/):
    best.pt            checkpoint at lowest validation ECG loss
    last.pt            final checkpoint
    train_latents.npy  (n_train, latent_dim) -- encoded training subjects
    train_ids.json     subject IDs matching train_latents rows
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parents[1]  # repo root (this script lives in training/)
sys.path.insert(0, str(HERE))

from data.beat_dataset import MeanBeatDataset, collate_mean_beats
from models import AutoEncoderDecoder

# ---------------------------------------------------------------------------
# Paths & defaults
# ---------------------------------------------------------------------------
SPLITS_PATH   = HERE / "data" / "processed" / "splits.json"
PROCESSED_DIR = HERE / "data" / "processed"
CKPT_DIR      = HERE / "checkpoints"

DEFAULT_EPOCHS     = 300
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR         = 1e-3
DEFAULT_LATENT_DIM = 128
DEFAULT_HIDDEN_DIM = 256
DEFAULT_N_LAYERS   = 5
DEFAULT_OMEGA_0    = 5.0
DEFAULT_LAMBDA_BP  = 1.0
DEFAULT_DROPOUT    = 0.1
DEFAULT_VAL_EVERY  = 20


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loaders(batch_size: int,
                 splits_path: Path = SPLITS_PATH,
                 processed_dir: Path = PROCESSED_DIR):
    train_ds = MeanBeatDataset("train", splits_path, processed_dir)
    val_ds   = MeanBeatDataset("val",   splits_path, processed_dir)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_mean_beats, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              collate_fn=collate_mean_beats, num_workers=0)
    return train_loader, val_loader, len(train_ds), len(val_ds)


# ---------------------------------------------------------------------------
# Train / val epoch
# ---------------------------------------------------------------------------
def train_epoch(model: AutoEncoderDecoder, loader: DataLoader,
                optimizer: torch.optim.Optimizer,
                device: torch.device) -> tuple[float, float, float]:
    model.train()
    tot_loss = tot_ecg = tot_bp = 0.0
    n = 0
    for batch in loader:
        mean_ecg = batch["mean_ecg"].to(device)
        mean_bp  = batch["mean_bp"].to(device)
        bp_valid = batch["bp_valid"].to(device)

        optimizer.zero_grad()
        out = model(mean_ecg, mean_bp, bp_valid)
        out["loss"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        tot_loss += out["loss"].item()
        tot_ecg  += out["ecg_loss"].item()
        tot_bp   += out["bp_loss"].item()
        n += 1

    return tot_loss / max(n, 1), tot_ecg / max(n, 1), tot_bp / max(n, 1)


def val_epoch(model: AutoEncoderDecoder, loader: DataLoader,
              device: torch.device) -> tuple[float, float]:
    model.eval()
    tot_ecg = tot_bp = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            mean_ecg = batch["mean_ecg"].to(device)
            mean_bp  = batch["mean_bp"].to(device)
            bp_valid = batch["bp_valid"].to(device)
            out = model(mean_ecg, mean_bp, bp_valid)
            tot_ecg += out["ecg_loss"].item()
            tot_bp  += out["bp_loss"].item()
            n += 1
    return tot_ecg / max(n, 1), tot_bp / max(n, 1)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_checkpoint(path: Path, model: AutoEncoderDecoder, epoch: int,
                    train_loss: float, val_ecg: float, cfg: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":       epoch,
        "train_loss":  train_loss,
        "val_ecg":     val_ecg,
        "model_state": model.state_dict(),
        "config":      cfg,
    }, path)


# ---------------------------------------------------------------------------
# Callable training function (used by grid_search.py)
# ---------------------------------------------------------------------------
def train_model(
    cfg: dict,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    device: torch.device,
    ckpt_dir: Path,
    *,
    epochs: int    = DEFAULT_EPOCHS,
    lr: float      = DEFAULT_LR,
    val_every: int = DEFAULT_VAL_EVERY,
    resume: Path | None = None,
) -> AutoEncoderDecoder:
    """Train an AutoEncoderDecoder and return it."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = AutoEncoderDecoder(**cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters", flush=True)

    optimizer = torch.optim.Adam([
        {"params": model.encoder.parameters(), "lr": lr},
        {"params": model.decoder.parameters(), "lr": lr * 0.1},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )

    start_epoch = 1
    best_val    = float("inf")

    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val    = ckpt.get("val_ecg", float("inf"))
        print(f"Resumed from epoch {ckpt['epoch']}  (best val_ecg: {best_val:.4f})",
              flush=True)

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        tr_loss, tr_ecg, tr_bp = train_epoch(model, train_loader, optimizer, device)
        scheduler.step()

        val_str = ""
        if epoch % val_every == 0:
            v_ecg, v_bp = val_epoch(model, val_loader, device)
            val_str = f" | val ecg={v_ecg:.4f} bp={v_bp:.4f}"
            if v_ecg < best_val:
                best_val = v_ecg
                save_checkpoint(ckpt_dir / "best.pt", model, epoch,
                                tr_loss, v_ecg, cfg)
                val_str += " ✓"

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]
        print(f"epoch {epoch:4d}/{epochs} | "
              f"loss {tr_loss:.4f}  ecg {tr_ecg:.4f}  bp {tr_bp:.4f}"
              f"{val_str} | lr {lr_now:.2e} | {elapsed:.0f}s", flush=True)

    save_checkpoint(ckpt_dir / "last.pt", model, epochs, tr_loss, best_val, cfg)

    # Encode all train subjects with the final encoder
    model.eval()
    all_z, all_ids = [], []
    for batch in train_loader:
        z = model.encode(batch["mean_ecg"].to(device),
                         batch["mean_bp"].to(device))
        all_z.append(z.cpu().numpy())
        all_ids.extend(batch["subject_id"])
    train_z = np.vstack(all_z)
    np.save(ckpt_dir / "train_latents.npy", train_z)
    (ckpt_dir / "train_ids.json").write_text(json.dumps(all_ids))

    print(f"\nDone. Best val ECG loss: {best_val:.4f}", flush=True)
    print(f"Latent table -> {ckpt_dir}/train_latents.npy  shape: {train_z.shape}",
          flush=True)
    return model


# ---------------------------------------------------------------------------
# Main (CLI entry point)
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs",      type=int,   default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size",  type=int,   default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr",          type=float, default=DEFAULT_LR)
    ap.add_argument("--latent-dim",  type=int,   default=DEFAULT_LATENT_DIM)
    ap.add_argument("--hidden-dim",  type=int,   default=DEFAULT_HIDDEN_DIM)
    ap.add_argument("--n-layers",    type=int,   default=DEFAULT_N_LAYERS)
    ap.add_argument("--omega-0",     type=float, default=DEFAULT_OMEGA_0)
    ap.add_argument("--lambda-bp",   type=float, default=DEFAULT_LAMBDA_BP)
    ap.add_argument("--dropout",     type=float, default=DEFAULT_DROPOUT)
    ap.add_argument("--val-every",   type=int,   default=DEFAULT_VAL_EVERY)
    ap.add_argument("--resume",      type=Path,  default=None)
    ap.add_argument("--ckpt-dir",    type=Path,  default=CKPT_DIR)
    args = ap.parse_args()

    device = get_device()
    print(f"Device: {device}", flush=True)

    train_loader, val_loader, n_train, n_val = make_loaders(args.batch_size)
    print(f"Train: {n_train} subjects | Val: {n_val} subjects | "
          f"Batch: {args.batch_size}", flush=True)

    cfg = dict(
        latent_dim = args.latent_dim,
        hidden_dim = args.hidden_dim,
        n_layers   = args.n_layers,
        omega_0    = args.omega_0,
        lambda_bp  = args.lambda_bp,
        dropout    = args.dropout,
    )
    train_model(cfg, train_loader, val_loader, device, args.ckpt_dir,
                epochs=args.epochs, lr=args.lr, val_every=args.val_every,
                resume=args.resume)


if __name__ == "__main__":
    main()
