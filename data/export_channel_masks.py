#!/usr/bin/env python3
"""Save one (n_beats, 2) boolean ECG/BP channel mask per split subject."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .beat_dataset import HERE, load_subject
else:
    from beat_dataset import HERE, load_subject


def export_masks(splits_path: Path, processed_dir: Path, output_dir: Path) -> dict:
    spec = json.loads(splits_path.read_text())
    ids = [sid for split in ("train", "val", "test") for sid in spec["splits"][split]]
    if len(ids) != len(set(ids)):
        raise ValueError("Subject IDs overlap between splits")
    output_dir.mkdir(parents=True, exist_ok=True)

    counts = {"subjects": 0, "beats": 0, "ecg_valid": 0, "bp_valid": 0}
    for sid in ids:
        mask = load_subject(sid, processed_dir, bp_policy="mask")["channel_mask"]
        np.save(output_dir / f"{sid}.npy", mask, allow_pickle=False)
        counts["subjects"] += 1
        counts["beats"] += mask.shape[0]
        counts["ecg_valid"] += int(mask[:, 0].sum())
        counts["bp_valid"] += int(mask[:, 1].sum())

    summary = {
        "source_splits": str(splits_path),
        "source_processed_dir": str(processed_dir),
        "channel_order": ["ECG", "BP"],
        "shape_per_subject": "(n_beats, 2)",
        "dtype": "bool",
        "bp_policy": "mask",
        "counts": counts,
    }
    (output_dir / "index.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=HERE / "processed" / "splits.json")
    parser.add_argument("--processed-dir", type=Path, default=HERE / "processed")
    parser.add_argument("--output-dir", type=Path, default=HERE / "processed" / "channel_masks")
    args = parser.parse_args()
    summary = export_masks(args.splits, args.processed_dir, args.output_dir)
    print("Saved", summary["counts"]["subjects"], "masks to", args.output_dir)
    print(summary["counts"])


if __name__ == "__main__":
    main()
