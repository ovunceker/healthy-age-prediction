#!/usr/bin/env python3
"""Train V6: ResNet-1D encoder + std waveforms + 7 HRV features (adds LF/HF/ratio).

Extends V5 by adding three frequency-domain HRV features to the scalar inputs:
  log(LF power), log(HF power), LF/HF ratio  (autonomic bands: 0.04–0.4 Hz)
giving a total of 7 HRV features (up from 4). The encoder architecture is
identical to V5 (ResNet-1D, 4 stages 32→64→128→256), only the HRV fusion
head changes shape (256+7 instead of 256+4).

Usage:
    python training/train_v6.py                        # defaults (500 epochs)
    python training/train_v6.py --resume checkpoints/base_v6/last.pt

Outputs (all under --ckpt-dir, default checkpoints/base_v6/):
    best.pt                       checkpoint at lowest validation ECG loss
    last.pt                       final checkpoint
    loss_log.json                 train/val losses at every val checkpoint
    {train,val,test}_latents.npy  latents from best checkpoint
    {train,val,test}_ids.json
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

from data.beat_dataset import (MeanBeatDatasetV4, N_HRV_SPECTRAL,
                                collate_mean_beats_v4)
from models import AutoEncoderDecoderV5

SPLITS_PATH   = HERE / "data" / "processed" / "splits.json"
PROCESSED_DIR = HERE / "data" / "processed"
CKPT_DIR      = HERE / "checkpoints" / "base_v6"

DEFAULT_EPOCHS     = 500
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR         = 1e-3
DEFAULT_LATENT_DIM = 256
DEFAULT_HIDDEN_DIM = 256
DEFAULT_N_LAYERS   = 5
DEFAULT_OMEGA_0    = 5.0
DEFAULT_LAMBDA_BP  = 1.0
DEFAULT_DROPOUT    = 0.1
DEFAULT_VAL_EVERY  = 20


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loaders(batch_size: int,
                 splits_path: Path = SPLITS_PATH,
                 processed_dir: Path = PROCESSED_DIR):
    train_ds = MeanBeatDatasetV4("train", splits_path, processed_dir, spectral=True)
    val_ds   = MeanBeatDatasetV4("val",   splits_path, processed_dir, spectral=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_mean_beats_v4, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              collate_fn=collate_mean_beats_v4, num_workers=0)
    return train_loader, val_loader, len(train_ds), len(val_ds)


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def train_epoch(model, loader, optimizer, device):
    model.train()
    tot_loss = tot_ecg = tot_bp = 0.0
    n = 0
    for batch in loader:
        b = _batch_to_device(batch, device)
        optimizer.zero_grad()
        out = model(b["mean_ecg"], b["std_ecg"], b["mean_bp"], b["std_bp"],
                    b["hrv"], b["bp_valid"])
        out["loss"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        tot_loss += out["loss"].item()
        tot_ecg  += out["ecg_loss"].item()
        tot_bp   += out["bp_loss"].item()
        n += 1
    return tot_loss / max(n, 1), tot_ecg / max(n, 1), tot_bp / max(n, 1)


def val_epoch(model, loader, device):
    model.eval()
    tot_ecg = tot_bp = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            b = _batch_to_device(batch, device)
            out = model(b["mean_ecg"], b["std_ecg"], b["mean_bp"], b["std_bp"],
                        b["hrv"], b["bp_valid"])
            tot_ecg += out["ecg_loss"].item()
            tot_bp  += out["bp_loss"].item()
            n += 1
    return tot_ecg / max(n, 1), tot_bp / max(n, 1)


def save_checkpoint(path, model, epoch, train_loss, val_ecg, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":       epoch,
        "train_loss":  train_loss,
        "val_ecg":     val_ecg,
        "model_state": model.state_dict(),
        "config":      cfg,
        "version":     "v6",
    }, path)


def train_model(cfg, train_loader, val_loader, device, ckpt_dir, *,
                epochs=DEFAULT_EPOCHS, lr=DEFAULT_LR,
                val_every=DEFAULT_VAL_EVERY, resume=None):
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model = AutoEncoderDecoderV5(**cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model (V6 = ResNet-1D + 7 HRV): {n_params:,} parameters", flush=True)

    optimizer = torch.optim.Adam([
        {"params": model.encoder.parameters(), "lr": lr},
        {"params": model.decoder.parameters(), "lr": lr * 0.1},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01)

    start_epoch = 1
    best_val    = float("inf")

    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val    = ckpt.get("val_ecg", float("inf"))
        print(f"Resumed from epoch {ckpt['epoch']}  (best val_ecg: {best_val:.4f})",
              flush=True)

    loss_log: list[dict] = []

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
            loss_log.append({
                "epoch":      epoch,
                "train_loss": round(tr_loss, 6),
                "train_ecg":  round(tr_ecg,  6),
                "train_bp":   round(tr_bp,   6),
                "val_ecg":    round(v_ecg,   6),
                "val_bp":     round(v_bp,    6),
            })
            import json as _json
            (ckpt_dir / "loss_log.json").write_text(_json.dumps(loss_log, indent=2))

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]
        print(f"epoch {epoch:4d}/{epochs} | "
              f"loss {tr_loss:.4f}  ecg {tr_ecg:.4f}  bp {tr_bp:.4f}"
              f"{val_str} | lr {lr_now:.2e} | {elapsed:.0f}s", flush=True)

    save_checkpoint(ckpt_dir / "last.pt", model, epochs, tr_loss, best_val, cfg)

    # Reload best checkpoint and encode all splits
    best_ckpt = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state"])
    model.eval()

    val_ds  = MeanBeatDatasetV4("val",  SPLITS_PATH, PROCESSED_DIR, spectral=True)
    test_ds = MeanBeatDatasetV4("test", SPLITS_PATH, PROCESSED_DIR, spectral=True)
    val_loader_enc  = DataLoader(val_ds,  batch_size=64, shuffle=False,
                                 collate_fn=collate_mean_beats_v4, num_workers=0)
    test_loader_enc = DataLoader(test_ds, batch_size=64, shuffle=False,
                                 collate_fn=collate_mean_beats_v4, num_workers=0)

    def _encode(ldr):
        zs, ids = [], []
        with torch.no_grad():
            for batch in ldr:
                b = _batch_to_device(batch, device)
                z = model.encode(b["mean_ecg"], b["std_ecg"],
                                 b["mean_bp"],  b["std_bp"], b["hrv"])
                zs.append(z.cpu().numpy())
                ids.extend(batch["subject_id"])
        return np.vstack(zs), ids

    print("\nEncoding all splits from best checkpoint …", flush=True)
    train_z, train_ids = _encode(train_loader)
    val_z,   val_ids   = _encode(val_loader_enc)
    test_z,  test_ids  = _encode(test_loader_enc)

    np.save(ckpt_dir / "train_latents.npy", train_z)
    np.save(ckpt_dir / "val_latents.npy",   val_z)
    np.save(ckpt_dir / "test_latents.npy",  test_z)
    (ckpt_dir / "train_ids.json").write_text(json.dumps(train_ids))
    (ckpt_dir / "val_ids.json").write_text(json.dumps(val_ids))
    (ckpt_dir / "test_ids.json").write_text(json.dumps(test_ids))

    print(f"\nDone. Best val ECG loss: {best_val:.4f}", flush=True)
    print(f"Latents saved: train {train_z.shape}  val {val_z.shape}  test {test_z.shape}",
          flush=True)
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs",     type=int,   default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int,   default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr",         type=float, default=DEFAULT_LR)
    ap.add_argument("--latent-dim", type=int,   default=DEFAULT_LATENT_DIM)
    ap.add_argument("--hidden-dim", type=int,   default=DEFAULT_HIDDEN_DIM)
    ap.add_argument("--n-layers",   type=int,   default=DEFAULT_N_LAYERS)
    ap.add_argument("--omega-0",    type=float, default=DEFAULT_OMEGA_0)
    ap.add_argument("--lambda-bp",  type=float, default=DEFAULT_LAMBDA_BP)
    ap.add_argument("--dropout",    type=float, default=DEFAULT_DROPOUT)
    ap.add_argument("--val-every",  type=int,   default=DEFAULT_VAL_EVERY)
    ap.add_argument("--resume",     type=Path,  default=None)
    ap.add_argument("--ckpt-dir",   type=Path,  default=CKPT_DIR)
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
        n_hrv      = N_HRV_SPECTRAL,  # 7: 4 time-domain + 3 frequency-domain
    )
    train_model(cfg, train_loader, val_loader, device, args.ckpt_dir,
                epochs=args.epochs, lr=args.lr, val_every=args.val_every,
                resume=args.resume)


if __name__ == "__main__":
    main()
