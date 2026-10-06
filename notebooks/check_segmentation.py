"""
Visual sanity check for beat segmentation, stratified across device types
and age groups, plus the subjects flagged with raw data gaps.

Run: python3 notebooks/check_segmentation.py
"""

import sys
sys.path.insert(0, '.')

import matplotlib.pyplot as plt
from data.segment_beats import segment_beats

# One young/mid/old subject per device type (device=0 -> two_lead,
# device=1 -> single_lead; see data/run_full_segmentation.py).
stratified_ids = {
    '0027': 'two_lead, age_group 1 (youngest)',
    '0021': 'two_lead, age_group 8 (mid)',
    '0188': 'two_lead, age_group 15 (oldest)',
    '0013': 'single_lead, age_group 1 (youngest)',
    '0104': 'single_lead, age_group 8 (mid)',
    '0304': 'single_lead, age_group 14 (oldest for this device)',
}

# Subjects flagged has_data_gap=True in data/segmentation_log.csv — check
# that the surviving (gap-filtered) beats still look like real heartbeats.
gap_flagged_ids = {
    '1011': 'data gap, 9.4% missing',
    '0167': 'data gap, 4.2% missing',
    '0634': 'data gap, 1.2% missing',
    '0172': 'data gap, 0.9% missing',
}

all_ids = {**stratified_ids, **gap_flagged_ids}

for sid, label in all_ids.items():
    try:
        beats, r_indices, meta = segment_beats(f'data/raw/{sid}')

        fig, axes = plt.subplots(3, 1, figsize=(8, 6))
        for i, ax in enumerate(axes):
            idx = i * (len(beats) // 3)
            ax.plot(beats[idx])
            ax.set_title(f"Subject {sid} ({label}) — Beat #{idx}")
        plt.tight_layout()
        plt.savefig(f'notebooks/sanity_check_{sid}.png')
        plt.close()

        print(f"{sid} ({label}): {len(r_indices)} peaks, {len(beats)} usable beats, "
              f"{meta['n_beats_dropped_gap']} dropped for gap overlap — OK")

    except Exception as e:
        print(f"{sid} ({label}): FAILED — {e}")
