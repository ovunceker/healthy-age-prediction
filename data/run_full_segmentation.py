#!/usr/bin/env python3
"""Full-cohort beat segmentation & cleaning for the Autonomic Aging dataset.

For every subject (all 1,121, labels not required at this stage):
  1. Read the WFDB record; identify channels (handles ECG1/ECG2 vs ECG, + NIBP).
  2. Pick ONE ECG lead per subject by signal quality (plausible-RR beat count).
  3. Sample THREE 5-minute windows (beginning / middle / end), pool the beats,
     de-duplicate any overlap (for records shorter than 15 min).
  4. Detect R-peaks with neurokit2; cut R-aligned ECG + aligned BP beats.
  5. Moderate QC: drop beats that overlap NaN gaps, are flat, are amplitude
     outliers, or have implausible surrounding RR intervals.
  6. Per-beat z-normalize; store normalized beats + R-peak indices + per-beat
     mean/std (so raw is fully recoverable).

Outputs:
  data/processed/<id>.npz   — per-subject beats + recovery metadata
  data/processed/manifest.csv — one row/subject: counts, lead used, status

NOTE: requires `wfdb` and `neurokit2` in the environment. Run from anywhere;
paths are resolved relative to this file.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent          # .../ecg/data
RAW_DIR = HERE / "raw"
OUT_DIR = HERE / "processed"
SUBJECT_INFO = RAW_DIR / "subject-info.csv"
MANIFEST = OUT_DIR / "manifest.csv"

# ----------------------------------------------------------------------------
# Config (all QC knobs live here)
# ----------------------------------------------------------------------------
FS = 1000                      # Hz (all channels in this dataset)
PRE_MS, POST_MS = 250, 400     # beat window around R-peak (ms)
PRE = PRE_MS * FS // 1000      # samples before R  -> 250
POST = POST_MS * FS // 1000    # samples after  R  -> 400
BEAT_LEN = PRE + POST          # 650

CHUNK_SEC = 5 * 60             # 5-minute windows
N_CHUNKS = 3                   # beginning / middle / end
BP_NAME = "NIBP"

# lead-quality probe: pick the ECG lead with the least high-frequency noise in
# the quiet between-beat baseline (normalized by QRS amplitude -> scale-invariant)
PROBE_SEC = 120                # seconds sampled from the middle to score leads
NOISE_HP_HZ = 40.0             # high-pass cutoff defining "noise" band
ECG_CLEAN_BAND = (0.5, 40.0)   # band defining the real ECG (for QRS amplitude)
MIN_PROBE_BEATS = 10           # a lead needs at least this many plausible beats to qualify

# moderate QC
RR_MIN_S, RR_MAX_S = 0.40, 1.80       # plausible RR gap (33-150 bpm)
FLAT_STD_EPS = 1e-6                    # below this std a beat is "flat"
AMP_OUTLIER_FACTOR = 3.0              # reject beats with range > factor * median range
MIN_BEATS = 20                        # subjects below this are flagged (not stored)


# ----------------------------------------------------------------------------
# Signal helpers
# ----------------------------------------------------------------------------
def interp_nan(x: np.ndarray):
    """Linear-interpolate NaNs; return (filled, nan_mask)."""
    x = x.astype(np.float64).copy()
    nan = np.isnan(x)
    if nan.any() and not nan.all():
        idx = np.arange(len(x))
        x[nan] = np.interp(idx[nan], idx[~nan], x[~nan])
    return x, nan


def detect_rpeaks(ecg_filled: np.ndarray, fs: int = FS) -> np.ndarray:
    """neurokit2 R-peak detection on an already NaN-free signal."""
    import neurokit2 as nk
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cleaned = nk.ecg_clean(ecg_filled, sampling_rate=fs)
        _, info = nk.ecg_peaks(cleaned, sampling_rate=fs)
    return np.asarray(info["ECG_R_Peaks"], dtype=int)


def plausible_rr_count(rpeaks: np.ndarray, fs: int = FS) -> int:
    """How many beats have a neighbouring RR interval in the plausible range."""
    if len(rpeaks) < 3:
        return 0
    rr = np.diff(rpeaks) / fs
    ok = (rr >= RR_MIN_S) & (rr <= RR_MAX_S)
    return int(ok.sum())


def _bandpass(sig, lo, hi, fs=FS):
    from scipy.signal import butter, filtfilt
    b, a = butter(3, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def _highpass(sig, cutoff, fs=FS):
    from scipy.signal import butter, filtfilt
    b, a = butter(3, cutoff / (fs / 2), btype="high")
    return filtfilt(b, a, sig)


def lead_noise_ratio(ecg_filled: np.ndarray, rpeaks: np.ndarray, fs: int = FS) -> float:
    """Scale-invariant noise score: high-frequency jitter in the quiet between-beat
    baseline divided by QRS amplitude. Lower = cleaner lead."""
    clean = _bandpass(ecg_filled, *ECG_CLEAN_BAND, fs=fs)   # the real ECG
    hp = _highpass(ecg_filled, NOISE_HP_HZ, fs=fs)          # noise band (>40 Hz)
    # baseline mask = between beats, skipping QRS/T (0.40 s after R) and next P (0.10 s before)
    mask = np.zeros(len(ecg_filled), dtype=bool)
    for a, b in zip(rpeaks[:-1], rpeaks[1:]):
        s, e = a + int(0.40 * fs), b - int(0.10 * fs)
        if e > s:
            mask[s:e] = True
    if mask.sum() < 0.5 * fs:          # too little baseline -> use whole signal
        mask[:] = True
    noise = float(np.std(hp[mask]))
    amp = float(np.percentile(np.abs(clean), 99))           # ~QRS height
    return noise / (amp + 1e-9)


# ----------------------------------------------------------------------------
# Lead selection
# ----------------------------------------------------------------------------
def ecg_channel_names(sig_names: list[str]) -> list[str]:
    return [n for n in sig_names if n.upper().startswith("ECG")]


def choose_lead(record, sig_names: list[str], fs: int = FS):
    """Pick the ECG lead with the LEAST between-beat noise (noise/QRS-amplitude ratio),
    among leads that carry a real ECG. On the one-channel device there's no choice.
    Falls back to ECG1 (then the first ECG channel) if none qualify."""
    candidates = ecg_channel_names(sig_names)
    if len(candidates) == 1:
        return candidates[0]

    total = record.p_signal.shape[0]
    s0 = max(0, total // 2 - PROBE_SEC * fs // 2)         # probe from the middle
    s1 = min(total, s0 + PROBE_SEC * fs)

    best, best_ratio = None, np.inf
    for name in candidates:
        sig = record.p_signal[s0:s1, sig_names.index(name)]
        filled, _ = interp_nan(sig)
        if np.nanstd(filled) < FLAT_STD_EPS:             # flat / railed -> skip
            continue
        rpeaks = detect_rpeaks(filled, fs)
        if plausible_rr_count(rpeaks, fs) < MIN_PROBE_BEATS:   # not a real ECG -> skip
            continue
        ratio = lead_noise_ratio(filled, rpeaks, fs)
        if ratio < best_ratio:
            best, best_ratio = name, ratio

    if best is not None:
        return best
    upper = {c.upper(): c for c in candidates}            # fallback if none qualified
    return upper.get("ECG1", candidates[0])


# ----------------------------------------------------------------------------
# Chunk windows (begin / middle / end), clamped to record length
# ----------------------------------------------------------------------------
def chunk_windows(total: int, fs: int):
    clen = CHUNK_SEC * fs
    if total <= clen:
        return [(0, total)]
    begin = (0, clen)
    end = (total - clen, total)
    mid_c = total // 2
    middle = (max(0, mid_c - clen // 2), min(total, mid_c + clen // 2))
    return [begin, middle, end]


# ----------------------------------------------------------------------------
# Beat segmentation + moderate QC for one window
# ----------------------------------------------------------------------------
def segment_window(ecg_raw, bp_raw, offset, fs=FS):
    """Return lists of (global_rpeak_idx, ecg_beat_raw, bp_beat_raw) passing QC-step-1.

    QC here handles: NaN overlap, flat, RR plausibility. Amplitude-outlier QC is
    applied later per-subject (needs the subject-wide median range).
    """
    ecg_filled, ecg_nan = interp_nan(ecg_raw)
    bp_filled, bp_nan = interp_nan(bp_raw)
    rpeaks = detect_rpeaks(ecg_filled, fs)
    if len(rpeaks) < 3:
        return []

    # RR plausibility: a beat is kept only if at least one neighbouring gap is sane
    rr = np.diff(rpeaks) / fs
    good_rr = np.zeros(len(rpeaks), dtype=bool)
    good_rr[:-1] |= (rr >= RR_MIN_S) & (rr <= RR_MAX_S)
    good_rr[1:] |= (rr >= RR_MIN_S) & (rr <= RR_MAX_S)

    out = []
    for i, r in enumerate(rpeaks):
        if not good_rr[i]:
            continue
        a, b = r - PRE, r + POST
        if a < 0 or b > len(ecg_filled):
            continue
        if ecg_nan[a:b].any() or bp_nan[a:b].any():   # overlaps a real gap
            continue
        eb = ecg_filled[a:b]
        if eb.std() < FLAT_STD_EPS:                    # flat
            continue
        out.append((offset + r, eb.copy(), bp_filled[a:b].copy()))
    return out


# ----------------------------------------------------------------------------
# Per-subject processing
# ----------------------------------------------------------------------------
def process_subject(sid: str, fs: int = FS):
    """Returns (arrays_dict_or_None, manifest_row)."""
    import wfdb
    row = {"id": sid, "device": "", "status": "", "ecg_lead": "",
           "n_detected": 0, "n_kept": 0, "n_rejected": 0, "note": ""}
    rec_path = RAW_DIR / sid
    if not (RAW_DIR / f"{sid}.dat").exists():
        row["status"] = "skipped_no_dat"
        return None, row
    try:
        record = wfdb.rdrecord(str(rec_path))
    except Exception as ex:
        row["status"] = "error"; row["note"] = str(ex)[:80]
        return None, row

    sig_names = record.sig_name
    if BP_NAME not in sig_names or not ecg_channel_names(sig_names):
        row["status"] = "skipped_missing_channel"; row["note"] = str(sig_names)
        return None, row

    lead = choose_lead(record, sig_names, fs)
    row["ecg_lead"] = lead
    ecg_full = record.p_signal[:, sig_names.index(lead)]
    bp_full = record.p_signal[:, sig_names.index(BP_NAME)]
    total = len(ecg_full)

    # collect beats across chunks, de-duplicate overlaps by global R index
    collected = {}  # global_idx -> (ecg_beat, bp_beat, chunk_id)
    for cid, (s0, s1) in enumerate(chunk_windows(total, fs)):
        for gidx, eb, pb in segment_window(ecg_full[s0:s1], bp_full[s0:s1], s0, fs):
            if gidx not in collected:
                collected[gidx] = (eb, pb, cid)
    row["n_detected"] = len(collected)
    if not collected:
        row["status"] = "skipped_no_beats"
        return None, row

    gidx = np.array(sorted(collected), dtype=np.int64)
    ecg_beats = np.stack([collected[g][0] for g in gidx])
    bp_beats = np.stack([collected[g][1] for g in gidx])
    chunk_id = np.array([collected[g][2] for g in gidx], dtype=np.int8)

    # amplitude-outlier QC (per-subject, robust): drop beats whose peak-to-peak
    # range is an extreme relative to the subject's median beat range
    ptp = np.ptp(ecg_beats, axis=1)
    med = np.median(ptp)
    keep = ptp <= AMP_OUTLIER_FACTOR * med
    row["n_rejected"] = int((~keep).sum())
    ecg_beats, bp_beats, gidx, chunk_id = (
        ecg_beats[keep], bp_beats[keep], gidx[keep], chunk_id[keep])

    if len(ecg_beats) < MIN_BEATS:
        row["status"] = "too_few_beats"; row["n_kept"] = int(len(ecg_beats))
        return None, row

    # per-beat z-normalization, storing mean/std for exact raw recovery
    ecg_mean = ecg_beats.mean(axis=1); ecg_std = ecg_beats.std(axis=1)
    bp_mean = bp_beats.mean(axis=1); bp_std = bp_beats.std(axis=1)
    ecg_norm = (ecg_beats - ecg_mean[:, None]) / ecg_std[:, None]
    bp_safe = np.where(bp_std < FLAT_STD_EPS, 1.0, bp_std)
    bp_norm = (bp_beats - bp_mean[:, None]) / bp_safe[:, None]
    # polarity: make the R deflection point up (consistent morphology).
    # We store the flip flag so raw recovery stays exact:
    #   raw_filtered_beat = (-1 if flip else 1) * ecg_norm * ecg_std + ecg_mean
    flip = ecg_norm[:, PRE] < 0
    ecg_norm[flip] *= -1

    row["status"] = "ok"; row["n_kept"] = int(len(ecg_norm))
    arrays = dict(
        ecg=ecg_norm.astype(np.float32), bp=bp_norm.astype(np.float32),
        ecg_mean=ecg_mean.astype(np.float32), ecg_std=ecg_std.astype(np.float32),
        bp_mean=bp_mean.astype(np.float32), bp_std=bp_std.astype(np.float32),
        ecg_flip=flip,                      # True where polarity was inverted
        rpeak_idx=gidx.astype(np.int64), chunk_id=chunk_id,
        ecg_lead=np.array(lead), fs=np.array(fs),
        pre=np.array(PRE), post=np.array(POST),
    )
    return arrays, row


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def load_subject_ids_and_meta():
    meta = {}
    with open(SUBJECT_INFO, newline="") as f:
        for r in csv.DictReader(f):
            meta[r["ID"]] = r
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="process first N (smoke test)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = load_subject_ids_and_meta()
    ids = sorted(meta)
    if args.limit:
        ids = ids[: args.limit]

    rows, t0 = [], time.time()
    for i, sid in enumerate(ids, 1):
        out_path = OUT_DIR / f"{sid}.npz"
        if out_path.exists() and not args.overwrite:
            # still record a manifest row from the cached file
            z = np.load(out_path)
            rows.append({"id": sid, "device": meta[sid]["Device"], "status": "cached",
                         "ecg_lead": str(z["ecg_lead"]), "n_detected": "",
                         "n_kept": int(z["ecg"].shape[0]), "n_rejected": "", "note": ""})
        else:
            arrays, row = process_subject(sid)
            row["device"] = meta[sid]["Device"]
            if arrays is not None:
                np.savez_compressed(out_path, **arrays)
            rows.append(row)
        if i % 25 == 0 or i == len(ids):
            dt = time.time() - t0
            print(f"  {i}/{len(ids)}  ({dt:.0f}s, {dt/i:.2f}s/subj)", flush=True)

    fieldnames = ["id", "device", "status", "ecg_lead",
                  "n_detected", "n_kept", "n_rejected", "note"]
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)

    # summary
    from collections import Counter
    st = Counter(r["status"] for r in rows)
    kept = sum(int(r["n_kept"]) for r in rows if str(r["n_kept"]).isdigit())
    print(f"\nDONE: {len(rows)} subjects | statuses={dict(st)} | total beats kept={kept}")
    print(f"manifest -> {MANIFEST}")


if __name__ == "__main__":
    main()
