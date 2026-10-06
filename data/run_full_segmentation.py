"""
Run beat segmentation across the full cohort and save per-subject beats
to data/processed/{id}.npz.

Two passes:
  1. Segment every subject, dropping any beat whose window overlaps a raw
     NaN gap (see data/segment_beats.py), and accumulate per-device-type
     mean/std over the surviving beats.
  2. Re-segment and z-score each subject's beats using its device type's
     mean/std (not a single global mean/std), then save.

Subjects whose fraction of missing raw samples exceeds DATA_GAP_THRESHOLD
are flagged `has_data_gap=True` in the log — they are NOT dropped, since
only their fabricated beats were removed. They're flagged so the team can
set them aside as a holdout group to check the model still reconstructs
reasonably on partial/lower-quality recordings, rather than mixing them
uncritically into normal train/val.

Usage:
    python3 data/run_full_segmentation.py
"""

import sys
sys.path.insert(0, '.')

import os
import glob
import csv

import numpy as np

from data.segment_beats import segment_beats

RAW_DIR = 'data/raw'
OUT_DIR = 'data/processed'
LOG_PATH = 'data/segmentation_log.csv'

# Subject 335 has no usable Age/Sex/BMI (see data/load_data.py) and is
# excluded from the cohort everywhere else on the team — skip it here too.
EXCLUDED_IDS = {'0335'}

# Below this many usable (non-fabricated) beats, a subject is flagged for
# manual review rather than trusted outright.
MIN_USABLE_BEATS = 10

# Subjects with at least this fraction of their raw ECG channel missing are
# flagged as a data-gap case. There's a clean separation in this cohort
# between a handful of subjects at 0.9%-9.4% missing and everyone else at
# <=0.03% (a few scattered single-sample dropouts) — 0.1% sits in that gap.
DATA_GAP_THRESHOLD = 0.001


def get_subject_ids():
    hea_files = glob.glob(os.path.join(RAW_DIR, '*.hea'))
    return sorted(os.path.splitext(os.path.basename(f))[0] for f in hea_files)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    subject_ids = get_subject_ids()

    # --- Pass 1: segment everyone, accumulate per-device-type stats ---
    device_sum = {}
    device_sumsq = {}
    device_count = {}
    failures = []

    for sid in subject_ids:
        if sid in EXCLUDED_IDS:
            continue
        try:
            beats, r_indices, meta = segment_beats(os.path.join(RAW_DIR, sid))
        except Exception as e:
            failures.append((sid, str(e)))
            continue

        if len(beats) == 0:
            continue

        dt = meta['device_type']
        device_sum[dt] = device_sum.get(dt, 0.0) + beats.sum()
        device_sumsq[dt] = device_sumsq.get(dt, 0.0) + np.square(beats).sum()
        device_count[dt] = device_count.get(dt, 0) + beats.size

    device_mean = {}
    device_std = {}
    for dt in device_count:
        mean = device_sum[dt] / device_count[dt]
        var = device_sumsq[dt] / device_count[dt] - mean ** 2
        device_mean[dt] = mean
        device_std[dt] = np.sqrt(var)

    print("Per-device normalization stats (from gap-filtered beats):")
    for dt in device_mean:
        print(f"  {dt}: mean={device_mean[dt]:.4f}, std={device_std[dt]:.4f}, "
              f"n_samples={device_count[dt]}")

    # --- Pass 2: re-segment, normalize per device type, save + log ---
    rows = []
    n_ok = 0
    n_gap_flagged = 0
    failures = []
    low_yield = []

    for sid in subject_ids:
        if sid in EXCLUDED_IDS:
            rows.append([sid, '', '', '', '', '', '', 'excluded', ''])
            continue

        record_path = os.path.join(RAW_DIR, sid)
        try:
            beats, r_indices, meta = segment_beats(record_path)
        except Exception as e:
            failures.append((sid, str(e)))
            rows.append([sid, '', '', '', '', '', '', 'failed', str(e)])
            continue

        dt = meta['device_type']
        frac_missing = meta['frac_missing']
        n_dropped_gap = meta['n_beats_dropped_gap']
        has_data_gap = frac_missing >= DATA_GAP_THRESHOLD
        if has_data_gap:
            n_gap_flagged += 1

        if len(beats) > 0:
            beats = (beats - device_mean[dt]) / device_std[dt]

        np.savez(
            os.path.join(OUT_DIR, f'{sid}.npz'),
            beats=beats,
            r_indices=r_indices,
            device_type=dt,
            frac_missing=frac_missing,
            has_data_gap=has_data_gap,
        )
        n_ok += 1

        status = 'ok'
        if len(beats) < MIN_USABLE_BEATS:
            low_yield.append((sid, len(beats)))
            status = 'low_yield'

        rows.append([
            sid, len(r_indices), len(beats), n_dropped_gap,
            dt, f"{frac_missing:.6f}", has_data_gap, status, '',
        ])

    with open(LOG_PATH, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'ID', 'n_r_peaks', 'n_beats', 'n_beats_dropped_gap',
            'device_type', 'frac_missing', 'has_data_gap', 'status', 'error',
        ])
        writer.writerows(rows)

    print(f"\nTotal subjects found: {len(subject_ids)}")
    print(f"Excluded: {sorted(EXCLUDED_IDS)}")
    print(f"Processed successfully: {n_ok}")
    print(f"Flagged has_data_gap (>= {DATA_GAP_THRESHOLD:.1%} missing): {n_gap_flagged}")
    print(f"Failed: {len(failures)}")
    for sid, reason in failures:
        print(f"  {sid}: {reason}")
    print(f"Low beat yield (<{MIN_USABLE_BEATS} usable beats): {len(low_yield)}")
    for sid, n in low_yield:
        print(f"  {sid}: {n} beats")
    print(f"\nLog written to {LOG_PATH}")


if __name__ == "__main__":
    main()
