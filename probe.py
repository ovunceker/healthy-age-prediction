#!/usr/bin/env python3
"""Probe the SIREN auto-decoder latents for age / sex / BMI.

Usage:
    python probe.py                        # encode val+test, fit probes, print results
    python probe.py --skip-encode          # reuse saved val/test latents (faster)
    python probe.py --encode-only          # just encode, skip probing
    python probe.py --val-steps 300        # more encode_new steps for better val/test latents

Outputs:
    checkpoints/val_latents.npy    (n_val, 128)   encoded validation subjects
    checkpoints/test_latents.npy   (n_test, 128)  encoded test subjects
    checkpoints/probe_results.json               metrics for all probes
"""
from __future__ import annotations

import argparse
import json
import math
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

SPLITS_PATH   = HERE / "data" / "processed" / "splits.json"
PROCESSED_DIR = HERE / "data" / "processed"
SUBJ_INFO     = HERE / "data" / "raw" / "subject-info.csv"
CKPT_DIR      = HERE / "checkpoints"

DEFAULT_CKPT       = CKPT_DIR / "last.pt"
DEFAULT_VAL_STEPS  = 200   # encode_new optimisation steps per val/test subject
DEFAULT_VAL_LR     = 1e-2  # encode_new learning rate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(ckpt_path: Path, device: torch.device) -> AutoDecoder:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = AutoDecoder(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def load_labels(splits_path: Path, subj_info_path: Path) -> dict[str, dict]:
    """Return {split_name: {subject_id: {age, sex, bmi}}}."""
    import csv

    with open(subj_info_path, newline="") as f:
        meta = {str(int(r["ID"])).zfill(4): r for r in csv.DictReader(f)}

    with open(splits_path) as f:
        splits = json.load(f)["splits"]

    out = {}
    for split_name, ids in splits.items():
        labels = {}
        for sid in ids:
            row = meta.get(sid, {})
            age_raw = row.get("Age_group", "")
            sex_raw = row.get("Sex", "")
            bmi_raw = row.get("BMI", "")
            def _parse(raw):
                try:
                    v = float(raw)
                    return None if math.isnan(v) else v
                except (ValueError, TypeError):
                    return None

            age = _parse(age_raw)
            sex = _parse(sex_raw)
            bmi = _parse(bmi_raw)
            labels[sid] = {"age": age, "sex": sex, "bmi": bmi}
        out[split_name] = labels
    return out


# ---------------------------------------------------------------------------
# Encode held-out subjects via encode_new
# ---------------------------------------------------------------------------
def encode_split(split: str, model: AutoDecoder, device: torch.device,
                 n_steps: int, lr: float) -> tuple[np.ndarray, list[str]]:
    """Encode all subjects in a split using encode_new. Returns (latents, subject_ids)."""
    ds = SubjectDataset(split, SPLITS_PATH, PROCESSED_DIR)
    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=collate_subjects, num_workers=0)

    latents_list = []
    subject_ids  = []
    t0 = time.time()

    model.decoder.eval()
    for i, batch in enumerate(loader):
        sid = batch["subject_id"][0]   # zero-padded string
        beats     = batch["signals"][:, :, 0, :].to(device)      # (1, N, 650)
        ecg_valid = batch["channel_mask"][:, :, 0].to(device)    # (1, N)
        beat_mask = batch["beat_mask"].to(device) & ecg_valid     # (1, N)

        if not beat_mask.any():
            # no valid beats — use zero latent
            z = torch.zeros(1, model.latent_dim)
        else:
            z = model.encode_new(beats, beat_mask, n_steps=n_steps, lr=lr)

        latents_list.append(z.cpu().numpy())
        subject_ids.append(sid)

        if (i + 1) % 20 == 0 or (i + 1) == len(ds):
            elapsed = time.time() - t0
            print(f"  [{split}] {i+1}/{len(ds)} subjects  ({elapsed:.0f}s)", flush=True)

    model.decoder.train()
    return np.vstack(latents_list), subject_ids


# ---------------------------------------------------------------------------
# Probes (sklearn)
# ---------------------------------------------------------------------------
def _arrays(latents_np: np.ndarray, subject_ids: list[str],
            labels: dict[str, dict], target: str):
    """Return (X, y) with subjects missing the target label removed."""
    X, y = [], []
    for i, sid in enumerate(subject_ids):
        val = labels.get(sid, {}).get(target)
        if val is not None and not (isinstance(val, float) and math.isnan(val)):
            X.append(latents_np[i])
            y.append(val)
    return np.array(X), np.array(y)


def fit_and_eval(train_z: np.ndarray, train_ids: list[str],
                 val_z:   np.ndarray, val_ids:   list[str],
                 test_z:  np.ndarray, test_ids:  list[str],
                 all_labels: dict[str, dict]) -> dict:
    """Fit linear probes and return metrics dict."""
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (mean_absolute_error, r2_score,
                                  accuracy_score, roc_auc_score)

    results = {}

    for target, probe_type in [("age", "regression"),
                                ("bmi", "regression"),
                                ("sex", "classification")]:
        # --- build train arrays ---
        X_tr, y_tr = _arrays(train_z, train_ids, all_labels["train"], target)
        X_va, y_va = _arrays(val_z,   val_ids,   all_labels["val"],   target)
        X_te, y_te = _arrays(test_z,  test_ids,  all_labels["test"],  target)

        if len(X_tr) == 0 or len(X_va) == 0:
            print(f"  Skipping {target}: no labeled examples in train or val.")
            continue

        # --- scale features ---
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_va_s = scaler.transform(X_va)
        X_te_s = scaler.transform(X_te) if len(X_te) > 0 else X_te

        if probe_type == "regression":
            probe = Ridge(alpha=1.0)
            probe.fit(X_tr_s, y_tr)
            for split_name, Xs, ys in [("val", X_va_s, y_va), ("test", X_te_s, y_te)]:
                if len(Xs) == 0:
                    continue
                pred = probe.predict(Xs)
                r2  = r2_score(ys, pred)
                mae = mean_absolute_error(ys, pred)
                results[f"{target}_{split_name}_r2"]  = round(float(r2),  4)
                results[f"{target}_{split_name}_mae"] = round(float(mae), 4)
                print(f"  {target:>5}  {split_name:>4} | R²={r2:.3f}  MAE={mae:.3f}")
        else:
            probe = LogisticRegression(max_iter=1000, C=1.0)
            probe.fit(X_tr_s, y_tr)
            for split_name, Xs, ys in [("val", X_va_s, y_va), ("test", X_te_s, y_te)]:
                if len(Xs) == 0:
                    continue
                pred     = probe.predict(Xs)
                pred_proba = probe.predict_proba(Xs)[:, 1]
                acc  = accuracy_score(ys, pred)
                try:
                    auc = roc_auc_score(ys, pred_proba)
                except Exception:
                    auc = float("nan")
                results[f"{target}_{split_name}_acc"] = round(float(acc), 4)
                results[f"{target}_{split_name}_auc"] = round(float(auc), 4)
                print(f"  {target:>5}  {split_name:>4} | Acc={acc:.3f}  AUC={auc:.3f}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt",         type=Path,  default=DEFAULT_CKPT)
    ap.add_argument("--val-steps",    type=int,   default=DEFAULT_VAL_STEPS,
                    help="encode_new optimisation steps per held-out subject")
    ap.add_argument("--val-lr",       type=float, default=DEFAULT_VAL_LR)
    ap.add_argument("--skip-encode",  action="store_true",
                    help="reuse existing val/test latent .npy files; skip encode_new")
    ap.add_argument("--encode-only",  action="store_true",
                    help="encode val+test and save latents, then exit")
    args = ap.parse_args()

    device = get_device()
    print(f"Device: {device}")
    print(f"Checkpoint: {args.ckpt}")

    model = load_model(args.ckpt, device)
    print(f"Model loaded — {sum(p.numel() for p in model.parameters()):,} params")

    all_labels = load_labels(SPLITS_PATH, SUBJ_INFO)

    # --- train latents (already computed) ---
    train_latents_path = CKPT_DIR / "train_latents.npy"
    train_z  = np.load(train_latents_path)
    with open(SPLITS_PATH) as f:
        raw_splits = json.load(f)["splits"]
    train_ids = raw_splits["train"]
    print(f"Train latents loaded: {train_z.shape}")

    # --- val latents ---
    val_latents_path = CKPT_DIR / "val_latents.npy"
    val_ids_path     = CKPT_DIR / "val_ids.json"

    if args.skip_encode and val_latents_path.exists():
        print("Reusing saved val latents …")
        val_z   = np.load(val_latents_path)
        val_ids = json.loads(val_ids_path.read_text())
    else:
        print(f"Encoding val subjects ({len(raw_splits['val'])}) via encode_new …")
        val_z, val_ids = encode_split("val", model, device,
                                      n_steps=args.val_steps, lr=args.val_lr)
        np.save(val_latents_path, val_z)
        val_ids_path.write_text(json.dumps(val_ids))
        print(f"  Saved → {val_latents_path}  shape {val_z.shape}")

    # --- test latents ---
    test_latents_path = CKPT_DIR / "test_latents.npy"
    test_ids_path     = CKPT_DIR / "test_ids.json"

    if args.skip_encode and test_latents_path.exists():
        print("Reusing saved test latents …")
        test_z   = np.load(test_latents_path)
        test_ids = json.loads(test_ids_path.read_text())
    else:
        print(f"Encoding test subjects ({len(raw_splits['test'])}) via encode_new …")
        test_z, test_ids = encode_split("test", model, device,
                                        n_steps=args.val_steps, lr=args.val_lr)
        np.save(test_latents_path, test_z)
        test_ids_path.write_text(json.dumps(test_ids))
        print(f"  Saved → {test_latents_path}  shape {test_z.shape}")

    if args.encode_only:
        print("Done (encode-only mode).")
        return

    # --- probe ---
    print("\nFitting linear probes …")
    results = fit_and_eval(train_z, train_ids,
                           val_z,   val_ids,
                           test_z,  test_ids,
                           all_labels)

    # --- save results ---
    out_path = CKPT_DIR / "probe_results.json"
    out_path.write_text(json.dumps(results, indent=2))

    # --- summary table ---
    print("\n" + "=" * 60)
    print(f"{'Target':>8}  {'Split':>5}  {'Metric':>8}  {'Value':>7}")
    print("-" * 60)
    for key, val in sorted(results.items()):
        parts = key.rsplit("_", 2)
        target, split, metric = parts[0], parts[1], parts[2]
        print(f"{target:>8}  {split:>5}  {metric:>8}  {val:>7.4f}")
    print("=" * 60)
    print(f"\nResults → {out_path}")


if __name__ == "__main__":
    main()
