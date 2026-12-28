#!/usr/bin/env python3
"""Grid search over encoder-decoder configs. Runs locally in ~30 minutes.

Configs ablate: omega_0, n_layers, and BP contribution (lambda_bp=0 ablation).
All subjects encoded with a single encoder forward pass -- no encode_new loop.
Writes checkpoints/<name>/ per config and checkpoints/grid_results.csv overall.

Two-step workflow (needed if sklearn and PyTorch live in different environments):
    # Step 1 — training + encoding (requires PyTorch/MPS, base env):
    python training/grid_search.py --encode-only

    # Step 2 — probes only (requires sklearn, ml_gpu_env):
    conda run -n ml_gpu_env python training/grid_search.py --probe-only

Usage:
    python training/grid_search.py               # full grid (single env with both)
    python training/grid_search.py --smoke-test  # 1 epoch, 10 subjects -- error check only
    python training/grid_search.py --encode-only # train + encode, skip probes
    python training/grid_search.py --probe-only  # load saved latents, run probes only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]  # repo root (this script lives in training/)
sys.path.insert(0, str(HERE))

SPLITS_PATH   = HERE / "data" / "processed" / "splits.json"
PROCESSED_DIR = HERE / "data" / "processed"
SUBJ_INFO     = HERE / "data" / "raw" / "subject-info.csv"

# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------
# Each config changes exactly ONE dimension vs. the base so effects are clear.
#   base      -- reference  (omega_0=5, 5 layers, with BP)
#   omega15   -- higher SIREN frequency (more capacity for sharp transitions)
#   deeper    -- 7-layer decoder (more network depth)
#   ecg_only  -- lambda_bp=0 ablation: does BP actually help?

CONFIGS = [
    dict(name="base_256",    latent_dim=256, hidden_dim=256, n_layers=5,
         omega_0=5.0, lambda_bp=1.0, dropout=0.1, epochs=500),
    dict(name="bp_low",      latent_dim=256, hidden_dim=256, n_layers=5,
         omega_0=5.0, lambda_bp=0.1, dropout=0.1, epochs=500),
    dict(name="bp_mid",      latent_dim=256, hidden_dim=256, n_layers=5,
         omega_0=5.0, lambda_bp=0.5, dropout=0.1, epochs=500),
    dict(name="ecg_only_256",latent_dim=256, hidden_dim=256, n_layers=5,
         omega_0=5.0, lambda_bp=0.0, dropout=0.1, epochs=500),
]


# ---------------------------------------------------------------------------
# Label loading
# ---------------------------------------------------------------------------
def load_labels() -> dict[str, dict]:
    with open(SUBJ_INFO, newline="") as f:
        meta = {r["ID"].zfill(4): r for r in csv.DictReader(f)}
    with open(SPLITS_PATH) as f:
        splits = json.load(f)["splits"]

    def _p(raw):
        try:
            v = float(raw); return None if math.isnan(v) else v
        except (ValueError, TypeError):
            return None

    out = {}
    for name, ids in splits.items():
        out[name] = {sid: {"age":    _p(meta.get(sid, {}).get("Age_group", "")),
                           "sex":    _p(meta.get(sid, {}).get("Sex",       "")),
                           "bmi":    _p(meta.get(sid, {}).get("BMI",       "")),
                           "device": _p(meta.get(sid, {}).get("Device",    ""))}
                     for sid in ids}
    return out


# ---------------------------------------------------------------------------
# Encode a split (single forward pass through the encoder)
# ---------------------------------------------------------------------------
def encode_split(split: str, model, device,
                 dataset=None,
                 max_subjects: int | None = None) -> tuple[np.ndarray, list[str]]:
    import torch
    from torch.utils.data import DataLoader
    from data.beat_dataset import MeanBeatDataset, collate_mean_beats
    ds     = dataset if dataset is not None else MeanBeatDataset(split, SPLITS_PATH, PROCESSED_DIR)
    loader = DataLoader(ds, batch_size=64, shuffle=False,
                        collate_fn=collate_mean_beats, num_workers=0)
    all_z, all_ids = [], []
    for batch in loader:
        z = model.encode(batch["mean_ecg"].to(device),
                         batch["mean_bp"].to(device))
        all_z.append(z.cpu().numpy())
        all_ids.extend(batch["subject_id"])
        if max_subjects and sum(len(x) for x in all_z) >= max_subjects:
            break
    Z   = np.vstack(all_z)
    ids = all_ids
    if max_subjects:
        Z, ids = Z[:max_subjects], ids[:max_subjects]
    return Z, ids


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------
def _xy(Z, sids, labels, target):
    X, y = [], []
    for i, sid in enumerate(sids):
        v = labels.get(sid, {}).get(target)
        if v is not None:
            X.append(Z[i]); y.append(v)
    return np.array(X), np.array(y)


def age_weights(y):
    from collections import Counter
    counts = Counter(y.astype(int))
    return np.array([len(y) / (len(counts) * counts[int(v)]) for v in y])


def _balanced_mae(y_true, y_pred):
    strata = np.unique(y_true)
    return float(np.mean([np.mean(np.abs(y_pred[y_true == s] - s)) for s in strata]))


def run_probes(train_z, train_ids, val_z, val_ids,
               test_z, test_ids, all_labels) -> list[dict]:
    from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (mean_absolute_error, r2_score,
                                 accuracy_score, roc_auc_score)
    from xgboost import XGBRegressor, XGBClassifier

    rows = []
    for target, task in [("age", "reg"), ("bmi", "reg"), ("sex", "cls")]:
        X_tr, y_tr = _xy(train_z, train_ids, all_labels["train"], target)
        X_va, y_va = _xy(val_z,   val_ids,   all_labels["val"],   target)
        X_te, y_te = _xy(test_z,  test_ids,  all_labels["test"],  target)
        if len(X_tr) == 0 or len(X_va) == 0:
            continue

        sc     = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_va_s = sc.transform(X_va)
        X_te_s = sc.transform(X_te) if len(X_te) > 0 else X_te

        w = age_weights(y_tr) if target == "age" else None

        if task == "reg":
            probes = [
                ("ridge", RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])),
                ("lasso", LassoCV(cv=5, random_state=42, max_iter=5000)),
                ("enet",  ElasticNetCV(cv=5, random_state=42, max_iter=5000,
                                       l1_ratio=[0.1, 0.5, 0.7, 0.9, 1.0])),
                ("xgb",   XGBRegressor(n_estimators=500, max_depth=4,
                                       learning_rate=0.05, subsample=0.8,
                                       colsample_bytree=0.8, random_state=42,
                                       early_stopping_rounds=20,
                                       eval_metric="rmse", verbosity=0)),
            ]
        else:
            probes = [
                ("logistic", LogisticRegressionCV(cv=5, max_iter=1000,
                                                  random_state=42)),
                ("xgb",      XGBClassifier(n_estimators=500, max_depth=4,
                                           learning_rate=0.05, subsample=0.8,
                                           colsample_bytree=0.8, random_state=42,
                                           early_stopping_rounds=20,
                                           eval_metric="logloss", verbosity=0)),
            ]

        for pname, probe in probes:
            print(f"  {target}/{pname} ...", flush=True)
            fit_kwargs = {}
            if w is not None:
                fit_kwargs["sample_weight"] = w
            if pname == "xgb":
                fit_kwargs["eval_set"] = [(X_va_s, y_va)]
                fit_kwargs["verbose"] = False
            try:
                probe.fit(X_tr_s, y_tr, **fit_kwargs)
            except TypeError:
                probe.fit(X_tr_s, y_tr)

            for sname, Xs, ys in [("val", X_va_s, y_va), ("test", X_te_s, y_te)]:
                if len(Xs) == 0:
                    continue
                pred = probe.predict(Xs)
                row  = dict(target=target, probe=pname, split=sname)
                if task == "reg":
                    row["r2"]   = round(float(r2_score(ys, pred)), 4)
                    row["mae"]  = round(float(mean_absolute_error(ys, pred)), 4)
                    row["bmae"] = round(_balanced_mae(ys, pred), 4) if target == "age" else row["mae"]
                    print(f"    {target} {pname:>10}  {sname:>5}  "
                          f"R2={row['r2']:.3f}  MAE={row['mae']:.3f}  bMAE={row['bmae']:.3f}")
                else:
                    proba = probe.predict_proba(Xs)[:, 1]
                    row["acc"] = round(float(accuracy_score(ys, pred)), 4)
                    try:    row["auc"] = round(float(roc_auc_score(ys, proba)), 4)
                    except: row["auc"] = float("nan")
                    print(f"    {target} {pname:>10}  {sname:>5}  "
                          f"Acc={row['acc']:.3f}  AUC={row['auc']:.3f}")
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke-test",  action="store_true")
    ap.add_argument("--encode-only", action="store_true",
                    help="train + encode, skip probes (use with base env)")
    ap.add_argument("--probe-only",  action="store_true",
                    help="skip training, load saved latents, run probes (use with ml_gpu_env)")
    args = ap.parse_args()

    all_labels = load_labels()

    # ------------------------------------------------------------------
    # --probe-only: skip training, load saved latents, run probes
    # ------------------------------------------------------------------
    if args.probe_only:
        all_rows = []
        for cfg in CONFIGS:
            name     = cfg["name"]
            ckpt_dir = HERE / "checkpoints" / name
            tz = ckpt_dir / "train_latents.npy"
            vz = ckpt_dir / "val_latents.npy"
            tez= ckpt_dir / "test_latents.npy"
            ti = ckpt_dir / "train_ids.json"
            vi = ckpt_dir / "val_ids.json"
            tei= ckpt_dir / "test_ids.json"
            if not (tz.exists() and vz.exists() and tez.exists()):
                print(f"Skipping {name}: latents not found (run --encode-only first).",
                      flush=True)
                continue
            train_z = np.load(tz); train_ids = json.loads(ti.read_text())
            val_z   = np.load(vz); val_ids   = json.loads(vi.read_text())
            test_z  = np.load(tez);test_ids  = json.loads(tei.read_text())
            print(f"\nProbes for {name} …", flush=True)
            rows = run_probes(train_z, train_ids, val_z, val_ids,
                              test_z, test_ids, all_labels)
            for r in rows:
                r["config"] = name
            all_rows.extend(rows)
            (ckpt_dir / "probe_results.json").write_text(json.dumps(rows, indent=2))

        if all_rows:
            out_dir  = HERE / "checkpoints"
            csv_path = out_dir / "grid_results.csv"
            fieldnames = ["config", "target", "probe", "split", "r2", "mae", "bmae", "acc", "auc"]
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for row in all_rows:
                    writer.writerow({col: row.get(col, "") for col in fieldnames})
            print(f"\nGrid results -> {csv_path}", flush=True)
        return

    # ------------------------------------------------------------------
    # Training + encoding path (requires PyTorch)
    from torch.utils.data import DataLoader
    from data.beat_dataset import MeanBeatDataset, collate_mean_beats
    from train_v2 import train_model, get_device

    device = get_device()

    if args.smoke_test:
        print("Device: {device}", flush=True)
        print("*** SMOKE TEST — results meaningless, checking for errors only ***",
              flush=True)
    else:
        print(f"Device: {device}", flush=True)

    # Preload datasets once -- shared across all configs
    print("Preloading mean beats …", flush=True)
    train_ds = MeanBeatDataset("train", SPLITS_PATH, PROCESSED_DIR)
    val_ds   = MeanBeatDataset("val",   SPLITS_PATH, PROCESSED_DIR)
    test_ds  = MeanBeatDataset("test",  SPLITS_PATH, PROCESSED_DIR)
    print("Datasets ready.\n", flush=True)

    all_rows: list[dict] = []

    for cfg in CONFIGS:
        name = cfg["name"]
        ckpt_dir = HERE / "checkpoints" / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*70}", flush=True)
        print(f"CONFIG: {name}  "
              f"(omega_0={cfg['omega_0']}, n_layers={cfg['n_layers']}, "
              f"lambda_bp={cfg['lambda_bp']})", flush=True)
        print(f"{'='*70}\n", flush=True)

        epochs     = 1   if args.smoke_test else cfg["epochs"]
        max_subj   = 10  if args.smoke_test else None
        batch_size = 4   if args.smoke_test else 64

        model_cfg = {k: cfg[k] for k in
                     ("latent_dim", "hidden_dim", "n_layers",
                      "omega_0", "lambda_bp", "dropout")}

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  collate_fn=collate_mean_beats, num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                                  collate_fn=collate_mean_beats, num_workers=0)

        print("Training …", flush=True)
        model = train_model(model_cfg, train_loader, val_loader, device,
                            ckpt_dir, epochs=epochs)
        model.eval()

        # Encode all three splits (< 1 second total)
        print("\nEncoding …", flush=True)
        train_z, train_ids = encode_split("train", model, device,
                                          dataset=train_ds, max_subjects=max_subj)
        val_z,   val_ids   = encode_split("val",   model, device,
                                          dataset=val_ds,   max_subjects=max_subj)
        test_z,  test_ids  = encode_split("test",  model, device,
                                          dataset=test_ds,  max_subjects=max_subj)
        print(f"  train {train_z.shape}  val {val_z.shape}  test {test_z.shape}",
              flush=True)

        # Persist latents so --probe-only can reload them without retraining
        np.save(ckpt_dir / "train_latents.npy", train_z)
        np.save(ckpt_dir / "val_latents.npy",   val_z)
        np.save(ckpt_dir / "test_latents.npy",  test_z)
        (ckpt_dir / "train_ids.json").write_text(json.dumps(train_ids))
        (ckpt_dir / "val_ids.json").write_text(json.dumps(val_ids))
        (ckpt_dir / "test_ids.json").write_text(json.dumps(test_ids))

        if args.encode_only:
            continue

        print(f"\nProbes for {name} …", flush=True)
        rows = run_probes(train_z, train_ids, val_z, val_ids,
                          test_z, test_ids, all_labels)
        for r in rows:
            r["config"] = name
        all_rows.extend(rows)
        (ckpt_dir / "probe_results.json").write_text(json.dumps(rows, indent=2))

    if args.encode_only or not all_rows:
        print("Done.", flush=True)
        return

    # Write master CSV
    out_dir  = HERE / "checkpoints"
    csv_path = out_dir / "grid_results.csv"
    fieldnames = ["config", "target", "probe", "split", "r2", "mae", "bmae", "acc", "auc"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in all_rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})
    print(f"\nGrid results -> {csv_path}", flush=True)

    # Summary table (val rows only, Ridge probe)
    print("\n" + "=" * 80)
    print(f"{'CONFIG':<12} {'TARGET':<6} {'PROBE':<10}  R2       MAE     bMAE    AUC/Acc")
    print("-" * 80)
    for r in [r for r in all_rows if r.get("split") == "val" and r.get("probe") in ("ridge", "logistic")]:
        if "r2" in r:
            print(f"{r['config']:<12} {r['target']:<6} {r['probe']:<10}  "
                  f"{r['r2']:.3f}    {r['mae']:.3f}   {r.get('bmae', r['mae']):.3f}")
        else:
            print(f"{r['config']:<12} {r['target']:<6} {r['probe']:<10}  "
                  f"{'':8}  {'':7}  {'':7}  "
                  f"Acc={r['acc']:.3f}  AUC={r.get('auc', float('nan')):.3f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
