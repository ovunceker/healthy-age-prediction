"""
Visual sanity check for beat segmentation, across multiple subjects.
Run: python3 notebooks/check_segmentation.py
"""

import sys
sys.path.insert(0, '.')

import matplotlib.pyplot as plt
from data.segment_beats import segment_beats

# spread across the ID range (1-1121), skip 335 (already known bad/missing metadata)
subject_ids = ['0050', '0200', '0335', '0500', '0800', '1000', '1100']

for sid in subject_ids:
    try:
        beats, r_indices = segment_beats(f'data/raw/{sid}')

        fig, axes = plt.subplots(3, 1, figsize=(8, 6))
        for i, ax in enumerate(axes):
            idx = i * (len(beats) // 3)
            ax.plot(beats[idx])
            ax.set_title(f"Subject {sid} — Beat #{idx}")
        plt.tight_layout()
        plt.savefig(f'notebooks/sanity_check_{sid}.png')
        plt.close()

        print(f"{sid}: {len(r_indices)} peaks, {len(beats)} usable beats — OK")

    except Exception as e:
        print(f"{sid}: FAILED — {e}")
