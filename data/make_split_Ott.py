#!/usr/bin/env python3
"""Create a subject-level split that reproduces Ott et al. (PLOS ONE 2024).

Ott et al. use a 60/20/20 subject-level split stratified by age group only
(no device, no sex), with every age group present in all three sets.  Their
per-age-group TRAINING counts are printed on the panels of their Fig 5
(they sum to 657, their Table 1 training size), so we copy those exactly.

The remaining subjects of each age group are divided between validation and
test.  Where that remainder is odd, one set has to get the extra subject.
Eight groups have an odd remainder: the four oldest (70-74, 75-79, 80-84,
85-92) give the extra subject to TEST, so these sparse groups end up with
>= 2 test subjects and per-group AUC can be reported for every group; the
other four give it to VALIDATION.  This keeps validation and test at exactly
219 subjects each, matching Ott's Table 1.

Within each age group, men and women are spread over train/val/test in
proportion (sex balancing, on by default; --no-sex-balance turns it off).
This only changes WHICH subjects go where, never how many per age group.

Resulting labelled counts: 657 train / 219 val / 219 test.  Subjects without
an age label go to train by default (they still help the unsupervised model
but are never used by the probes), as in make_splits.py.

Usage:
    python data/make_split_Ott.py                      # -> data/processed/splits_ott.json
    python data/make_split_Ott.py --output some/path.json --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "processed" / "manifest.csv"
DEFAULT_OUTPUT = HERE / "processed" / "splits_ott.json"

AGE_LABELS = ["18-19", "20-24", "25-29", "30-34", "35-39", "40-44", "45-49",
              "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-84",
              "85-92"]

# Training subjects per age group (1..15), read from Ott et al. Fig 5 panels.
OTT_TRAIN_COUNTS = {1: 28, 2: 253, 3: 138, 4: 63, 5: 26, 6: 30, 7: 30, 8: 30,
                    9: 11, 10: 14, 11: 11, 12: 8, 13: 4, 14: 7, 15: 4}
OTT_TABLE1 = {"train": 657, "val": 219, "test": 219}

MIN_VAL, MIN_TEST = 1, 2


def load_subjects(manifest: Path, subject_info: Path) -> tuple[dict, list, Counter, dict]:
    """Return {age_group: [ids]}, unlabeled ids, dropped statuses, metadata."""
    with manifest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or "id" not in rows[0] or "status" not in rows[0]:
        raise ValueError("Expected a nonempty manifest with id and status columns")
    with subject_info.open(newline="") as f:
        meta = {r["ID"].zfill(4): r for r in csv.DictReader(f)}

    groups: dict[int, list[str]] = defaultdict(list)
    unlabeled: list[str] = []
    dropped: Counter = Counter()
    seen: set[str] = set()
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
        age = (meta.get(sid, {}).get("Age_group", "") or "").strip()
        if not age or age.lower() == "nan":
            unlabeled.append(sid)
        else:
            groups[int(float(age))].append(sid)
    return groups, unlabeled, dropped, meta


def allocate(groups: dict[int, list[str]]) -> dict[int, tuple[int, int, int]]:
    """Per age group: (n_train, n_val, n_test)."""
    if set(groups) != set(OTT_TRAIN_COUNTS):
        raise ValueError(f"Unexpected age groups: {sorted(groups)}")
    remainders = {}
    for g, ids in groups.items():
        r = len(ids) - OTT_TRAIN_COUNTS[g]
        if r < MIN_VAL + MIN_TEST:
            raise ValueError(f"Age group {AGE_LABELS[g-1]}: only {r} subjects left "
                             f"after Ott's {OTT_TRAIN_COUNTS[g]} training subjects")
        remainders[g] = r

    # Odd remainders: oldest half -> extra subject to test, rest -> to val.
    odd = sorted((g for g, r in remainders.items() if r % 2), reverse=True)
    if len(odd) % 2:
        raise ValueError("Odd number of odd remainders: val/test cannot be equal")
    extra_to_test = set(odd[: len(odd) // 2])

    plan = {}
    for g, r in remainders.items():
        half = r // 2
        if r % 2 == 0:
            n_val, n_test = half, half
        elif g in extra_to_test:
            n_val, n_test = half, half + 1
        else:
            n_val, n_test = half + 1, half
        if n_val < MIN_VAL or n_test < MIN_TEST:
            raise ValueError(f"Age group {AGE_LABELS[g-1]}: val={n_val}, test={n_test}")
        plan[g] = (OTT_TRAIN_COUNTS[g], n_val, n_test)
    return plan


def _sex(meta: dict, sid: str) -> str:
    """'M' (Sex == 0), 'F' (Sex == 1) or 'U' (missing)."""
    s = (meta[sid].get("Sex", "") or "").strip()
    return {"0": "M", "0.0": "M", "1": "F", "1.0": "F"}.get(s, "U")


def assign_sex_balanced(groups: dict, plan: dict, meta: dict,
                        rng: np.random.Generator, splits: dict) -> None:
    """Fill val/test with the planned number of subjects per age group while
    keeping the share of men close to the overall share in every set.

    Within one age group the number of men sent to val/test is the group's
    proportional share, rounded down or up; the direction is chosen so that
    the RUNNING total over all age groups stays on target (otherwise
    per-group rounding drifts in one direction).
    Which individuals are chosen is random (seeded).
    """
    ideal = {"test": 0.0, "val": 0.0}      # cumulative ideal number of men
    placed = {"test": 0, "val": 0}         # cumulative men actually placed
    for g in sorted(groups):
        n_train, n_val, n_test = plan[g]
        pools = {k: [s for s in sorted(groups[g]) if _sex(meta, s) == k] for k in "MFU"}
        for pool in pools.values():
            rng.shuffle(pool)
        n = len(groups[g])
        n_men = len(pools["M"])
        for split, n_split in (("test", n_test), ("val", n_val)):
            share = n_men * n_split / n            # this group's ideal number of men
            ideal[split] += share
            men = round(ideal[split]) - placed[split]
            # Stay within this group's own share (rounded down or up), so no
            # age group is skewed just to fix the global total.
            # A share of >= 0.5 always yields at least one man, so a sparse
            # age group never loses all its men to train through rounding.
            low = max(math.floor(share), 1 if share >= 0.5 else 0)
            men = min(max(men, low), math.ceil(share))
            # Feasible range given who is still unassigned in this group.
            others = len(pools["F"]) + len(pools["U"])
            men = max(n_split - others, min(men, n_split, len(pools["M"])))
            men = max(men, 0)
            chosen = [pools["M"].pop() for _ in range(men)]
            rest = n_split - men
            n_f = min(rest, len(pools["F"]))
            chosen += [pools["F"].pop() for _ in range(n_f)]
            chosen += [pools["U"].pop() for _ in range(rest - n_f)]
            splits[split].extend(chosen)
            placed[split] += men
        for pool in pools.values():
            splits["train"].extend(pool)


def make_split_ott(manifest: Path, output: Path, seed: int = 42,
                   subject_info: Path | None = None,
                   unlabeled_to_train: bool = True,
                   sex_balance: bool = True) -> dict:
    subject_info = subject_info or HERE / "raw" / "subject-info.csv"
    if not subject_info.is_file():
        raise FileNotFoundError(f"Subject metadata is required: {subject_info}")
    groups, unlabeled, dropped, meta = load_subjects(manifest, subject_info)
    plan = allocate(groups)

    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    if sex_balance:
        assign_sex_balanced(groups, plan, meta, rng, splits)
    else:
        for g in sorted(groups):
            ids = np.array(sorted(groups[g]))
            rng.shuffle(ids)
            _, n_val, n_test = plan[g]
            splits["test"].extend(ids[:n_test].tolist())
            splits["val"].extend(ids[n_test:n_test + n_val].tolist())
            splits["train"].extend(ids[n_test + n_val:].tolist())

    # Per-age-group counts must match the plan, so every group stays reportable.
    for g, (n_tr, n_va, n_te) in plan.items():
        got = tuple(sum(int(float(meta[s]["Age_group"])) == g for s in splits[k])
                    for k in ("train", "val", "test"))
        if got != (n_tr, n_va, n_te):
            raise AssertionError(f"Age group {AGE_LABELS[g-1]}: got {got}, planned {plan[g]}")

    labeled_counts = {k: len(v) for k, v in splits.items()}
    if labeled_counts != OTT_TABLE1:
        raise AssertionError(f"Counts {labeled_counts} differ from Ott Table 1 {OTT_TABLE1}")
    labeled = {k: list(v) for k, v in splits.items()}
    if unlabeled_to_train:
        splits["train"].extend(unlabeled)
    for ids in splits.values():
        ids.sort()
    all_ids = sum(splits.values(), [])
    if len(all_ids) != len(set(all_ids)):
        raise AssertionError("Subject leakage between splits")

    def sex_counts(ids):
        c = Counter({"M": "male", "F": "female", "U": "unknown"}[_sex(meta, s)] for s in ids)
        return dict(sorted(c.items()))

    try:
        source_manifest = str(manifest.resolve().relative_to(HERE.parent.resolve()))
    except ValueError:
        source_manifest = manifest.name
    result = {
        "source_manifest": source_manifest,
        "seed": seed,
        "unit": "subject",
        "protocol": "Ott et al. 2024: 60/20/20, age-group stratified; "
                    "train counts copied from their Fig 5; sparse groups "
                    f">= {MIN_VAL} val and >= {MIN_TEST} test",
        "stratified_by": ["Age_group", "Sex"] if sex_balance else ["Age_group"],
        "missing_age_policy": "train_only" if unlabeled_to_train else "excluded",
        "excluded_status_counts": dict(dropped),
        "per_age_group": {AGE_LABELS[g - 1]: dict(zip(("train", "val", "test"), plan[g]))
                          for g in sorted(plan)},
        "labeled_counts": labeled_counts,
        "sex_counts_labeled": {k: sex_counts(v) for k, v in labeled.items()},
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject-info", type=Path, default=None)
    parser.add_argument("--exclude-unlabeled", action="store_true",
                        help="Leave subjects without an age label out entirely "
                             "(default: add them to train)")
    parser.add_argument("--no-sex-balance", action="store_true",
                        help="Assign subjects within each age group purely at random "
                             "(the original version of this split)")
    args = parser.parse_args()
    result = make_split_ott(args.manifest, args.output, args.seed,
                            args.subject_info, not args.exclude_unlabeled,
                            not args.no_sex_balance)
    print("Saved", args.output)
    print(f"{'age group':>9}  train  val  test")
    for label, c in result["per_age_group"].items():
        print(f"{label:>9}  {c['train']:5d}  {c['val']:3d}  {c['test']:4d}")
    print("labeled:", result["labeled_counts"], " (Ott Table 1:", OTT_TABLE1, ")")
    print("total incl. unlabeled:", result["counts"])
    for k, c in result["sex_counts_labeled"].items():
        n = sum(c.values())
        print(f"sex ({k}, labeled): {c}  -> {c.get('male', 0) / n:.1%} male")


if __name__ == "__main__":
    main()
