#!/usr/bin/env python3
"""HRV-only baseline vs the v7 latent (reviewer ablation: HRV-only vs joint).

Question: how much of v7's age performance could be obtained from the four
HRV features alone?  v7 feeds the same four numbers (mean RR, SDNN, RMSSD,
pNN50; data/beat_dataset.compute_hrv_features, whole-recording R-peaks)
into its encoder next to the beat waveforms, so a probe on those four
numbers is the "HRV-only" counterpart of the joint v7 model.

Feature sets compared (all on the Ott-matched split, same subjects):
  HRV-4          the four HRV features, standardised across subjects
                 (the real HRV-only baseline)
  HRV-4 (v7 view) the same four features after a per-subject LayerNorm
                 across the 4 features, i.e. what v7's encoder receives
                 before its learnable affine (nn.LayerNorm(4) in
                 models/autodecoder_v7.py): shows how much HRV information
                 survives that normalisation
  v7 latent      z from checkpoints/base_v7_ott (joint: waveforms + HRV)

Probes (identical protocol to report.ipynb): scaler fit on train only,
early stopping / hyperparameters chosen on VALIDATION, test scored once.
  age   XGBoost classifier -> macro-AUC + per-group AUC (Ott comparison)
        XGBoost regressor, rounded to the age group -> MAE/RMSE/r (headline)
        LR, GPR, SVR, RVR, XGBoost, continuous years (Schumann comparison)
  sex   XGBoost classifier -> AUC, accuracy
  BMI   XGBoost regressor  -> MAE, r
Uncertainty: 95% bootstrap CI over test subjects (B resamples).  The same
resamples are used for every feature set, so paired differences
(v7 latent - HRV-4) get their own CI: if it excludes 0, the latent carries
information beyond HRV.

Usage:
    python analysis/probe_hrv_only.py
    python analysis/probe_hrv_only.py --splits data/processed/splits_ott.json \
        --v7 checkpoints/base_v7_ott --out results/hrv_only --B 2000
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.gaussian_process.kernels import ConstantKernel as CK
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBClassifier, XGBRegressor

HERE = Path(__file__).resolve().parents[1]  # repo root (this script lives in analysis/)
sys.path.insert(0, str(HERE))

from data.beat_dataset import compute_hrv_features  # noqa: E402
AGE_MID = {1: 18.5, 2: 22., 3: 27., 4: 32., 5: 37., 6: 42., 7: 47., 8: 52.,
           9: 57., 10: 62., 11: 67., 12: 72., 13: 77., 14: 82., 15: 88.5}
AGE_LABELS = ['18-19', '20-24', '25-29', '30-34', '35-39', '40-44', '45-49',
              '50-54', '55-59', '60-64', '65-69', '70-74', '75-79', '80-84', '85-92']
HRV_NAMES = ['mean_rr_ms', 'sdnn_ms', 'rmssd_ms', 'pnn50']
XGB_KW = dict(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8,
              colsample_bytree=0.8, early_stopping_rounds=30, random_state=42, verbosity=0)
OTT = {'XGBoost HRV-only': (0.74, 0.69, 0.79), 'XGBoost HRV+SR': (0.77, 0.72, 0.80),
       'XResNet50': (0.74, 0.70, 0.77)}
SCHUMANN = {'LR': (6.39, 0.77), 'GPR': (5.64, 0.81), 'SVR': (6.45, 0.77), 'RVR': (6.15, 0.77)}


# --------------------------------------------------------------------------- features
def hrv_table(splits: dict, processed: Path, cache: Path) -> pd.DataFrame:
    """Four HRV features per subject, computed exactly as v7's dataset does."""
    ids = sorted(sum(splits.values(), []))
    if cache.is_file():
        df = pd.read_csv(cache, dtype={'ID': str}).set_index('ID')
        if set(ids) <= set(df.index):
            return df
    rows = []
    for i, sid in enumerate(ids, 1):
        with np.load(processed / f'{sid}.npz', allow_pickle=False) as z:
            feats = compute_hrv_features(z['rpeak_idx'].astype(np.int64))
        rows.append(dict(ID=sid, **dict(zip(HRV_NAMES, feats.tolist()))))
        if i % 200 == 0:
            print(f'  HRV features: {i}/{len(ids)}', flush=True)
    df = pd.DataFrame(rows).set_index('ID')
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df


def layernorm_view(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Per-subject normalisation across the 4 features, as nn.LayerNorm(4) does."""
    mu = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


# --------------------------------------------------------------------------- RVR
class RVR:
    """Relevance vector regression (Tipping 2001), same as in report.ipynb."""

    def __init__(self, gamma, max_iter=5000, tol=1e-3, thr=1e9):
        self.gamma, self.max_iter, self.tol, self.thr = gamma, max_iter, tol, thr

    def _phi(self, X):
        return np.column_stack([np.ones(len(X)), rbf_kernel(X, self.Xtr, gamma=self.gamma)])

    def fit(self, X, y):
        self.Xtr, self.ym, self.ys = X, y.mean(), y.std()
        t = (y - self.ym) / self.ys
        Phi = self._phi(X)
        N = len(t)
        keep = np.arange(Phi.shape[1])
        alpha = np.full(Phi.shape[1], 1e-2)
        beta = 1.0 / (0.1 * np.var(t))
        for _ in range(self.max_iter):
            P = Phi[:, keep]
            Sigma = np.linalg.pinv(beta * P.T @ P + np.diag(alpha))
            mu = beta * Sigma @ P.T @ t
            g = np.clip(1 - alpha * np.diag(Sigma), 1e-12, 1.0)
            new_alpha = g / (mu ** 2 + 1e-30)
            beta = max(N - g.sum(), 1e-6) / (np.sum((t - P @ mu) ** 2) + 1e-12)
            delta = np.max(np.abs(np.log(new_alpha + 1e-300) - np.log(alpha + 1e-300)))
            mask = new_alpha < self.thr
            keep, alpha = keep[mask], new_alpha[mask]
            if mask.all() and delta < self.tol:
                break
        P = Phi[:, keep]
        self.mu = beta * np.linalg.solve(beta * P.T @ P + np.diag(alpha), P.T @ t)
        self.keep = keep
        return self

    def predict(self, X):
        return self._phi(X)[:, self.keep] @ self.mu * self.ys + self.ym


# --------------------------------------------------------------------------- probes
def macro_auc(y, proba):
    aucs = [roc_auc_score(y == k, proba[:, k]) for k in np.unique(y) if 0 < (y == k).sum() < len(y)]
    return float(np.mean(aucs))


def fit_probes(X: dict, lab: dict) -> dict:
    """Fit every probe on one feature set; return test predictions.

    Each target uses every subject that has THAT label (as in report.ipynb),
    with the scaler fit on those training subjects only.  All test subjects
    have an age label, so test rows are the same for every target.
    """
    def prep(key):
        ok = {s: ~np.isnan(lab[s][key]) for s in ('train', 'val', 'test')}
        sc = StandardScaler().fit(X['train'][ok['train']])
        return ([sc.transform(X[s][ok[s]]) for s in ('train', 'val', 'test')],
                [lab[s][key][ok[s]] for s in ('train', 'val', 'test')], ok['test'])

    (Xtr, Xva, Xte), (gtr, gva, _), ok_te = prep('age')
    if not ok_te.all():
        raise ValueError('every test subject must have an age label')
    gtr, gva = gtr.astype(int), gva.astype(int)
    ytr, yva = np.vectorize(AGE_MID.get)(gtr), np.vectorize(AGE_MID.get)(gva)
    out = {}

    clf = XGBClassifier(eval_metric='mlogloss', **XGB_KW)
    clf.fit(Xtr, gtr - 1, eval_set=[(Xva, gva - 1)], verbose=False)
    out['age_proba'] = clf.predict_proba(Xte)

    reg = XGBRegressor(eval_metric='rmse', **XGB_KW)
    reg.fit(Xtr, gtr, eval_set=[(Xva, gva)], verbose=False)
    out['age_years_rounded'] = np.vectorize(AGE_MID.get)(
        np.clip(np.round(reg.predict(Xte)), 1, 15).astype(int))

    def best_on_val(cands):
        fitted = [m.fit(Xtr, ytr) for m in cands]
        return min(fitted, key=lambda m: mean_absolute_error(yva, m.predict(Xva)))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        regs = {
            'LR': LinearRegression().fit(Xtr, ytr),
            'GPR': best_on_val([GaussianProcessRegressor(
                kernel=CK(1.0, (1e-3, 1e3)) * RBF(16.0, (1e-1, 1e4))
                + (WhiteKernel(0.5, (1e-5, 1e1)) if white else 0 * CK(1.0, 'fixed')),
                alpha=1e-6 if white else 1e-2, normalize_y=True,
                n_restarts_optimizer=3, random_state=0) for white in (True, False)]),
            'SVR': best_on_val([SVR(kernel='rbf', C=C, gamma=g, epsilon=e) for C, g, e in
                                itertools.product([1, 3, 10, 30, 100], ['scale', 1e-3, 3e-3, 1e-2],
                                                  [0.5, 1, 2])]),
            'RVR': best_on_val([RVR(gamma=g) for g in [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]]),
            'XGBoost': XGBRegressor(eval_metric='rmse', **XGB_KW).fit(
                Xtr, ytr, eval_set=[(Xva, yva)], verbose=False),
        }
    out['age_years'] = {k: m.predict(Xte) for k, m in regs.items()}

    # sex / BMI: predictions for ALL test rows (metrics drop rows without the label)
    (Str, Sva, _), (s_tr, s_va, _), _ = prep('sex')
    sc_sex = StandardScaler().fit(X['train'][~np.isnan(lab['train']['sex'])])
    sclf = XGBClassifier(eval_metric='logloss', **XGB_KW)
    sclf.fit(Str, s_tr.astype(int), eval_set=[(Sva, s_va.astype(int))], verbose=False)
    out['sex_p'] = sclf.predict_proba(sc_sex.transform(X['test']))[:, 1]

    (Btr, Bva, _), (b_tr, b_va, _), _ = prep('bmi')
    sc_bmi = StandardScaler().fit(X['train'][~np.isnan(lab['train']['bmi'])])
    breg = XGBRegressor(eval_metric='rmse', **XGB_KW)
    breg.fit(Btr, b_tr, eval_set=[(Bva, b_va)], verbose=False)
    out['bmi_pred'] = breg.predict(sc_bmi.transform(X['test']))
    return out


def metric_fns(lab_te: dict) -> dict:
    """name -> f(pred_dict, idx) for test-index sample idx."""
    y = np.vectorize(AGE_MID.get)(lab_te['age'])
    g0 = lab_te['age'] - 1
    sex, bmi = lab_te['sex'], lab_te['bmi']

    def ok(arr, i):
        return i[~np.isnan(arr[i])]

    fns = {
        'age_macro_auc': lambda p, i: macro_auc(g0[i], p['age_proba'][i]),
        'age_mae':       lambda p, i: float(np.mean(np.abs(y[i] - p['age_years_rounded'][i]))),
        'age_rmse':      lambda p, i: float(np.sqrt(np.mean((y[i] - p['age_years_rounded'][i]) ** 2))),
        'age_r':         lambda p, i: float(pearsonr(y[i], p['age_years_rounded'][i])[0]),
        'sex_auc':       lambda p, i: float(roc_auc_score(sex[ok(sex, i)], p['sex_p'][ok(sex, i)])),
        'sex_acc':       lambda p, i: float(accuracy_score(sex[ok(sex, i)], p['sex_p'][ok(sex, i)] > 0.5)),
        'bmi_mae':       lambda p, i: float(np.mean(np.abs(bmi[ok(bmi, i)] - p['bmi_pred'][ok(bmi, i)]))),
        'bmi_r':         lambda p, i: float(pearsonr(bmi[ok(bmi, i)], p['bmi_pred'][ok(bmi, i)])[0]),
    }
    for name in ('LR', 'GPR', 'SVR', 'RVR', 'XGBoost'):
        fns[f'{name}_mae'] = (lambda n: lambda p, i: float(np.mean(np.abs(y[i] - p['age_years'][n][i]))))(name)
        fns[f'{name}_r'] = (lambda n: lambda p, i: float(pearsonr(y[i], p['age_years'][n][i])[0]))(name)
    return fns


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--splits', type=Path, default=HERE / 'data' / 'processed' / 'splits_ott.json')
    ap.add_argument('--processed', type=Path, default=HERE / 'data' / 'processed')
    ap.add_argument('--subject-info', type=Path, default=HERE / 'data' / 'raw' / 'subject-info.csv')
    ap.add_argument('--v7', type=Path, default=HERE / 'checkpoints' / 'base_v7_ott')
    ap.add_argument('--out', type=Path, default=HERE / 'results' / 'hrv_only')
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    splits = json.loads(args.splits.read_text())['splits']
    info = pd.read_csv(args.subject_info)
    info['ID'] = info['ID'].astype(str).str.zfill(4)
    info = info.set_index('ID')

    print('Computing HRV features …', flush=True)
    hrv = hrv_table(splits, args.processed, args.out / 'hrv_features.csv')

    # v7 latents, keyed by subject ID
    z_by_id = {}
    for s in ('train', 'val', 'test'):
        ids = json.loads((args.v7 / f'{s}_ids.json').read_text())
        if sorted(ids) != sorted(splits[s]):
            raise ValueError(f'{args.v7} was not trained on {args.splits} ({s} differs)')
        z_by_id.update(zip(ids, np.load(args.v7 / f'{s}_latents.npy')))

    # all subjects per split, fixed order shared by every feature set; labels may be NaN
    def col(ids, c):
        return np.array([info.loc[i, c] if i in info.index else np.nan for i in ids], dtype=float)

    sets, labels = {}, {}
    for s in ('train', 'val', 'test'):
        ids = list(splits[s])
        labels[s] = dict(ids=ids, age=col(ids, 'Age_group'), sex=col(ids, 'Sex'), bmi=col(ids, 'BMI'))
        raw = hrv.loc[ids, HRV_NAMES].to_numpy(np.float64)
        sets.setdefault('HRV-4', {})[s] = raw
        sets.setdefault('HRV-4 (v7 view)', {})[s] = layernorm_view(raw)
        sets.setdefault('v7 latent', {})[s] = np.stack([z_by_id[i] for i in ids])
    n_zero = int((hrv.loc[sum((labels[s]['ids'] for s in labels), []), HRV_NAMES].abs().sum(axis=1) == 0).sum())
    print('age-labelled subjects: ' + ', '.join(
        f"{s} {int((~np.isnan(labels[s]['age'])).sum())}" for s in labels)
        + f'; subjects with all-zero HRV (too few R-peaks): {n_zero}')

    preds = {}
    for name, X in sets.items():
        print(f'Fitting probes on {name} …', flush=True)
        preds[name] = fit_probes(X, labels)
    labels['test']['age'] = labels['test']['age'].astype(int)

    # point estimates + bootstrap CIs, same resamples for every feature set
    fns = metric_fns(labels['test'])
    n = len(labels['test']['ids'])
    rng = np.random.default_rng(args.seed)
    boot_idx = [rng.integers(0, n, n) for _ in range(args.B)]
    full = np.arange(n)
    results = {name: {} for name in sets}
    boots = {name: {} for name in sets}
    print(f'Bootstrapping (B = {args.B}) …', flush=True)
    for name in sets:
        for m, f in fns.items():
            b = np.array([f(preds[name], i) for i in boot_idx])
            boots[name][m] = b
            lo, hi = np.percentile(b, [2.5, 97.5])
            results[name][m] = dict(point=f(preds[name], full), ci95=[float(lo), float(hi)])
    paired = {}
    for other in ('HRV-4', 'HRV-4 (v7 view)'):
        key = f'v7 latent - {other}'
        paired[key] = {}
        for m in fns:
            d = boots['v7 latent'][m] - boots[other][m]
            lo, hi = np.percentile(d, [2.5, 97.5])
            point = results['v7 latent'][m]['point'] - results[other][m]['point']
            paired[key][m] = dict(point=float(point), ci95=[float(lo), float(hi)],
                                  excludes_zero=bool(lo > 0 or hi < 0))

    # per-group AUC (point estimates)
    g0 = labels['test']['age'] - 1
    per_group = {name: {AGE_LABELS[k]: float(roc_auc_score(g0 == k, preds[name]['age_proba'][:, k]))
                        for k in range(15) if 0 < (g0 == k).sum() < n} for name in sets}
    per_group['n_test'] = {AGE_LABELS[k]: int((g0 == k).sum()) for k in range(15)}

    # ---- print ----
    def fmt(r, d=3):
        return f"{r['point']:.{d}f} ({r['ci95'][0]:.{d}f}, {r['ci95'][1]:.{d}f})"
    names = list(sets)
    print('\n=== Test set, n = %d (95%% bootstrap CI) ===' % n)
    print(f"{'metric':<16}" + ''.join(f'{nm:>28}' for nm in names))
    for m in fns:
        d = 2 if 'mae' in m or 'rmse' in m else 3
        print(f'{m:<16}' + ''.join(f'{fmt(results[nm][m], d):>28}' for nm in names))
    print('\n=== Paired difference v7 latent - HRV-4 (positive = latent better for AUC/r/acc, '
          'negative = better for MAE/RMSE) ===')
    for m, r in paired['v7 latent - HRV-4'].items():
        flag = '  *' if r['excludes_zero'] else ''
        print(f"{m:<16}{r['point']:+.3f}  ({r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}){flag}")
    print('  * = 95% CI excludes 0')
    print('\nReference, Ott et al. macro-AUC (supervised):',
          ', '.join(f'{k} {v[0]:.2f} ({v[1]:.2f}, {v[2]:.2f})' for k, v in OTT.items()))
    print('Reference, Schumann et al. (supervised, 20x5-fold CV) MAE / r:',
          ', '.join(f'{k} {v[0]:.2f} / {v[1]:.2f}' for k, v in SCHUMANN.items()))

    args.out.mkdir(parents=True, exist_ok=True)
    out = dict(splits=str(args.splits), v7=str(args.v7), B=args.B, seed=args.seed, n_test=n,
               feature_sets=names, results=results, paired=paired, per_group_auc=per_group,
               references=dict(ott_macro_auc=OTT, schumann_mae_r=SCHUMANN))
    (args.out / 'results.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f'\nSaved {args.out / "results.json"} and {args.out / "hrv_features.csv"}')


if __name__ == '__main__':
    main()
