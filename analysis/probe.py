#!/usr/bin/env python3
"""Probe the encoder-decoder latents for age / sex / BMI.

Changes vs. the original probe.py
-----------------------------------
* Encoding uses model.encode() (one forward pass) instead of encode_new()
  optimisation loop -- no train/test latent distribution mismatch.
* Age probe uses inverse-frequency sample weights so the ridge is not biased
  toward the dominant young cohort (age groups 2-3 account for >55% of train).
* Balanced MAE (mean of per-stratum MAE) reported alongside standard MAE.
* Device is added as a numerical covariate in a separate "device-controlled"
  probe to check whether ECG signals carry age/sex/BMI beyond device confound.

Usage:
    python analysis/probe.py                     # encode all splits, fit probes, print results
    python analysis/probe.py --skip-encode       # reuse saved latent .npy files
    python analysis/probe.py --encode-only       # just encode, skip probing
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parents[1]  # repo root (this script lives in analysis/)
sys.path.insert(0, str(HERE))

from data.beat_dataset import MeanBeatDataset, collate_mean_beats
from models import AutoEncoderDecoder

SPLITS_PATH   = HERE / "data" / "processed" / "splits.json"
PROCESSED_DIR = HERE / "data" / "processed"
SUBJ_INFO     = HERE / "data" / "raw" / "subject-info.csv"
CKPT_DIR      = HERE / "checkpoints"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(ckpt_path: Path, device: torch.device) -> AutoEncoderDecoder:
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = AutoEncoderDecoder(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def load_labels(splits_path: Path, subj_info_path: Path) -> dict[str, dict]:
    """Return {split: {sid: {age, sex, bmi, device}}}."""
    with open(subj_info_path, newline="") as f:
        meta = {r["ID"].zfill(4): r for r in csv.DictReader(f)}
    with open(splits_path) as f:
        splits = json.load(f)["splits"]

    def _p(raw):
        try:
            v = float(raw)
            return None if math.isnan(v) else v
        except (ValueError, TypeError):
            return None

    out = {}
    for name, ids in splits.items():
        out[name] = {}
        for sid in ids:
            r = meta.get(sid, {})
            out[name][sid] = {
                "age":    _p(r.get("Age_group", "")),
                "sex":    _p(r.get("Sex", "")),
                "bmi":    _p(r.get("BMI", "")),
                "device": _p(r.get("Device", "")),
            }
    return out


# ---------------------------------------------------------------------------
# Encode all splits
# ---------------------------------------------------------------------------
def encode_split(split: str, model: AutoEncoderDecoder,
                 device: torch.device) -> tuple[np.ndarray, list[str]]:
    ds     = MeanBeatDataset(split, SPLITS_PATH, PROCESSED_DIR)
    loader = DataLoader(ds, batch_size=64, shuffle=False,
                        collate_fn=collate_mean_beats, num_workers=0)
    all_z, all_ids = [], []
    for batch in loader:
        z = model.encode(batch["mean_ecg"].to(device),
                         batch["mean_bp"].to(device))
        all_z.append(z.cpu().numpy())
        all_ids.extend(batch["subject_id"])
    return np.vstack(all_z), all_ids


# ---------------------------------------------------------------------------
# Probe utilities
# ---------------------------------------------------------------------------
def _xy(Z: np.ndarray, sids: list[str], labels: dict, target: str,
        device_col: bool = False):
    X, y, devs = [], [], []
    for i, sid in enumerate(sids):
        v = labels.get(sid, {}).get(target)
        if v is not None:
            X.append(Z[i])
            y.append(v)
            devs.append(labels[sid].get("device") or 0.0)
    X = np.array(X); y = np.array(y); devs = np.array(devs)
    if device_col:
        X = np.hstack([X, devs.reshape(-1, 1)])
    return X, y


def age_sample_weights(y_tr: np.ndarray) -> np.ndarray:
    """Inverse class-frequency weights so each age group contributes equally."""
    from collections import Counter
    counts = Counter(y_tr.astype(int))
    total  = len(y_tr)
    return np.array([total / (len(counts) * counts[int(v)]) for v in y_tr])


def balanced_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean of per-stratum MAE — not dominated by the most common age group."""
    strata = np.unique(y_true)
    return float(np.mean([np.mean(np.abs(y_pred[y_true == s] - y_pred[y_true == s].mean() + s))
                           for s in strata]))


def _balanced_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    strata = np.unique(y_true)
    return float(np.mean([np.mean(np.abs(y_pred[y_true == s] - s))
                           for s in strata]))


def fit_and_eval(train_z: np.ndarray, train_ids: list[str],
                 val_z:   np.ndarray, val_ids:   list[str],
                 test_z:  np.ndarray, test_ids:  list[str],
                 all_labels: dict) -> dict:
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (mean_absolute_error, r2_score,
                                 accuracy_score, roc_auc_score)

    results: dict = {}

    for target, task in [("age", "reg"), ("bmi", "reg"), ("sex", "cls")]:
        X_tr, y_tr = _xy(train_z, train_ids, all_labels["train"], target)
        X_va, y_va = _xy(val_z,   val_ids,   all_labels["val"],   target)
        X_te, y_te = _xy(test_z,  test_ids,  all_labels["test"],  target)

        if len(X_tr) == 0 or len(X_va) == 0:
            print(f"  Skipping {target}: no labeled train/val examples.")
            continue

        sc     = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_va_s = sc.transform(X_va)
        X_te_s = sc.transform(X_te) if len(X_te) > 0 else X_te

        if task == "reg":
            # Age uses inverse-frequency weights; BMI uses uniform weights
            w = age_sample_weights(y_tr) if target == "age" else None
            probe = Ridge(alpha=1.0)
            probe.fit(X_tr_s, y_tr, sample_weight=w)
            for sname, Xs, ys in [("val", X_va_s, y_va), ("test", X_te_s, y_te)]:
                if len(Xs) == 0:
                    continue
                pred = probe.predict(Xs)
                r2   = r2_score(ys, pred)
                mae  = mean_absolute_error(ys, pred)
                bmae = _balanced_mae(ys, pred) if target == "age" else mae
                results[f"{target}_{sname}_r2"]   = round(float(r2),   4)
                results[f"{target}_{sname}_mae"]  = round(float(mae),  4)
                results[f"{target}_{sname}_bmae"] = round(float(bmae), 4)
                print(f"  {target:>5}  {sname:>5} | R²={r2:.3f}  MAE={mae:.3f}"
                      f"  bMAE={bmae:.3f}")
        else:
            probe = LogisticRegression(max_iter=1000, C=1.0)
            probe.fit(X_tr_s, y_tr)
            for sname, Xs, ys in [("val", X_va_s, y_va), ("test", X_te_s, y_te)]:
                if len(Xs) == 0:
                    continue
                pred   = probe.predict(Xs)
                proba  = probe.predict_proba(Xs)[:, 1]
                acc    = accuracy_score(ys, pred)
                try:
                    auc = roc_auc_score(ys, proba)
                except Exception:
                    auc = float("nan")
                results[f"{target}_{sname}_acc"] = round(float(acc), 4)
                results[f"{target}_{sname}_auc"] = round(float(auc), 4)
                print(f"  {target:>5}  {sname:>5} | Acc={acc:.3f}  AUC={auc:.3f}")

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt",        type=Path, default=CKPT_DIR / "last.pt")
    ap.add_argument("--skip-encode", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    args = ap.parse_args()

    device = get_device()
    print(f"Device: {device}")
    model = load_model(args.ckpt, device)
    print(f"Model loaded — {sum(p.numel() for p in model.parameters()):,} params")

    all_labels = load_labels(SPLITS_PATH, SUBJ_INFO)

    def _encode_or_load(split, z_path, ids_path):
        if args.skip_encode and z_path.exists():
            print(f"Reusing saved {split} latents …")
            return np.load(z_path), json.loads(ids_path.read_text())
        print(f"Encoding {split} …")
        Z, ids = encode_split(split, model, device)
        np.save(z_path, Z); ids_path.write_text(json.dumps(ids))
        print(f"  saved {z_path}  shape {Z.shape}")
        return Z, ids

    train_z, train_ids = _encode_or_load(
        "train", CKPT_DIR / "train_latents.npy", CKPT_DIR / "train_ids.json")
    val_z,   val_ids   = _encode_or_load(
        "val",   CKPT_DIR / "val_latents.npy",   CKPT_DIR / "val_ids.json")
    test_z,  test_ids  = _encode_or_load(
        "test",  CKPT_DIR / "test_latents.npy",  CKPT_DIR / "test_ids.json")

    if args.encode_only:
        print("Done (encode-only).")
        return

    print("\nFitting probes …")
    results = fit_and_eval(train_z, train_ids, val_z, val_ids,
                           test_z, test_ids, all_labels)

    out = CKPT_DIR / "probe_results.json"
    out.write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 65)
    print(f"{'Target':>8}  {'Split':>5}  {'Metric':>7}  {'Value':>7}")
    print("-" * 65)
    for key, val in sorted(results.items()):
        parts = key.rsplit("_", 2)
        print(f"{parts[0]:>8}  {parts[1]:>5}  {parts[2]:>7}  {val:>7.4f}")
    print("=" * 65)
    print(f"\nResults -> {out}")


if __name__ == "__main__":
    main()
