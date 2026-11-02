#!/usr/bin/env python3
"""Create reproducible subject-level splits from the segmentation manifest."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "processed" / "manifest.csv"


def make_splits(manifest: Path, output: Path, seed: int = 42,
                subject_info: Path | None = None,
                include_missing_age: bool = False) -> dict:
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "id" not in rows[0] or "status" not in rows[0]:
        raise ValueError("Expected a nonempty Part 1 manifest with id and status columns")

    seen = set()
    groups = defaultdict(list)
    dropped = Counter()
    if subject_info is None:
        subject_info = HERE / "raw" / "subject-info.csv"
    if not subject_info.is_file():
        raise FileNotFoundError(f"Subject metadata is required: {subject_info}")
    with subject_info.open(newline="") as f:
        metadata = {r["ID"].zfill(4): r for r in csv.DictReader(f)}
    age_by_id = {}
    for row in rows:
        sid = row["id"].zfill(4)
        if sid in seen:
            raise ValueError(f"Duplicate subject ID in manifest: {sid}")
        seen.add(sid)
        if row["status"] not in ("ok", "cached"):
            dropped[row["status"]] += 1
            continue
        if not (manifest.parent / f"{sid}.npz").is_file():
            raise FileNotFoundError(f"Manifest lists {sid} as processed, but its NPZ is missing")
        # First reproduce the full subject split, then remove missing-age IDs.
        # Filtering afterwards preserves membership in the existing split.
        age = (metadata.get(sid, {}).get("Age_group", "") or "").strip()
        age = age if age and age.lower() != "nan" else "unknown"
        age_by_id[sid] = age
        groups[(row.get("device", "unknown"), age)].append(sid)

    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for group in sorted(groups):
        ids = np.array(sorted(groups[group]))
        rng.shuffle(ids)
        n = len(ids)
        n_test = round(n * 0.15)
        n_val = round(n * 0.15)
        # Tiny strata stay in train; validation/test are balanced across
        # the cohort without requiring every rare age/device cell in each.
        if n < 4:
            n_test = n_val = 0
        elif n_test + n_val >= n:
            n_val = max(0, n - n_test - 1)
        splits["test"].extend(ids[:n_test].tolist())
        splits["val"].extend(ids[n_test:n_test+n_val].tolist())
        splits["train"].extend(ids[n_test+n_val:].tolist())
    for ids in splits.values():
        ids.sort()
    excluded_missing_age_counts = {key: 0 for key in splits}
    if not include_missing_age:
        for key, ids in splits.items():
            kept = [sid for sid in ids if age_by_id[sid] != "unknown"]
            excluded_missing_age_counts[key] = len(ids) - len(kept)
            splits[key] = kept
    all_ids = sum(splits.values(), [])
    if len(all_ids) != len(set(all_ids)):
        raise AssertionError("Subject leakage between splits")

    try:
        source_manifest = str(manifest.resolve().relative_to(HERE.parent.resolve()))
    except ValueError:
        source_manifest = manifest.name
    result = {
        "source_manifest": source_manifest,
        "seed": seed,
        "unit": "subject",
        "stratified_by": ["device", "Age_group"],
        "age_filter": "Age_group present" if not include_missing_age else "none",
        "excluded_status_counts": dict(dropped),
        "excluded_missing_age_counts": excluded_missing_age_counts,
        "counts": {key: len(value) for key, value in splits.items()},
        "splits": splits,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=HERE / "processed" / "splits.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject-info", type=Path, default=None)
    parser.add_argument("--include-missing-age", action="store_true",
                        help="Reproduce the full split, including unknown-age subjects")
    args = parser.parse_args()
    result = make_splits(args.manifest, args.output, args.seed, args.subject_info,
                         args.include_missing_age)
    print("Saved", args.output)
    print(result["counts"])


if __name__ == "__main__":
    main()
