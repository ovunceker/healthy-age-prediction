"""Quality-aware full-cohort ECG segmentation implemented as one standalone file.

This is an independent, optimized alternative to ``data/run_full_segmentation.py``.
It does not import or modify the original segmentation implementation.

Main improvements
-----------------
* Scores every ECG channel and selects the least noisy lead. For ECG1/ECG2
  records, ECG1 is never selected merely because it appears first.
* Measures noise from the residual between the raw and cleaned signal inside
  adjacent R-peak intervals, with penalties for gaps, flatlines, clipping, and
  implausible R-R intervals.
* Removes beats that cross a boundary, overlap missing samples, or have extreme
  residual noise.
* Attempts all 1,121 headers and records every failure/drop/review outcome.
* Produces stratified spot checks across device types and age groups.

Run from the repository root::

    python data/my_run_full_segmentation.py

The input defaults to the unmodified PhysioNet v1.0.0 files in
``my_data/raw``. All derived outputs stay below ``my_data/results`` or
``my_data/processed``, so the original author's files and outputs are not
modified. Use ``--verify-only`` to validate every official SHA-256 checksum
without running segmentation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any
import warnings

import neurokit2 as nk
import numpy as np
import wfdb


EXPECTED_SUBJECTS = 1121
DATASET_VERSION = "1.0.0"
PHYSIONET_PAGE = (
    "https://physionet.org/content/autonomic-aging-cardiovascular/1.0.0/"
)
PHYSIONET_S3_URI = (
    "s3://physionet-open/autonomic-aging-cardiovascular/1.0.0/"
)
REQUIRED_DATASET_FILES = (
    "LICENSE.txt",
    "RECORDS",
    "SHA256SUMS.txt",
    "subject-info.csv",
)
WINDOW_MS = (-200, 400)
MIN_RR_SECONDS = 0.30
MAX_RR_SECONDS = 2.00
MAX_MISSING_FRACTION = 0.50
MAX_BEAT_NOISE_RATIO = 0.50
REVIEW_CHANNEL_NOISE = 0.50
DATA_GAP_THRESHOLD = 0.001
MIN_USABLE_BEATS = 10

LOG_FIELDS = [
    "ID",
    "age_group",
    "device_code",
    "device_type",
    "lead_layout",
    "available_ecg_channels",
    "selected_channel",
    "selected_channel_noise",
    "channel_noise_scores",
    "channel_errors",
    "n_r_peaks_detected",
    "n_beats",
    "n_beats_dropped_edge",
    "n_beats_dropped_gap",
    "n_beats_dropped_noise",
    "frac_missing",
    "has_data_gap",
    "status",
    "error",
]


class MissingECGChannelError(ValueError):
    """The WFDB record contains no signal whose name includes ECG."""


class UnusableECGError(ValueError):
    """All ECG candidates failed basic signal-quality checks."""


class DatasetValidationError(RuntimeError):
    """The source directory is not the expected official PhysioNet dataset."""


def _record_ids_from_manifest(raw_dir: Path) -> list[str]:
    records_path = raw_dir / "RECORDS"
    if not records_path.is_file():
        raise DatasetValidationError(f"missing official manifest: {records_path}")
    record_ids = [line.strip() for line in records_path.read_text().splitlines()]
    record_ids = [record_id for record_id in record_ids if record_id]
    if len(record_ids) != EXPECTED_SUBJECTS or len(set(record_ids)) != len(record_ids):
        raise DatasetValidationError(
            f"official RECORDS must contain {EXPECTED_SUBJECTS} unique IDs; "
            f"found {len(record_ids)} lines and {len(set(record_ids))} unique IDs"
        )
    return record_ids


def validate_dataset_structure(raw_dir: Path) -> dict[str, Any]:
    """Validate official manifests and report absent signal files without repair."""
    raw_dir = raw_dir.resolve()
    missing_manifests = [
        name for name in REQUIRED_DATASET_FILES if not (raw_dir / name).is_file()
    ]
    if missing_manifests:
        raise DatasetValidationError(
            f"missing official dataset files in {raw_dir}: {missing_manifests}"
        )
    record_ids = _record_ids_from_manifest(raw_dir)
    missing_headers = [
        record_id for record_id in record_ids if not (raw_dir / f"{record_id}.hea").is_file()
    ]
    if missing_headers:
        raise DatasetValidationError(
            f"missing headers for {len(missing_headers)} official records: "
            f"{missing_headers[:10]}"
        )
    missing_signal_files = [
        record_id for record_id in record_ids if not (raw_dir / f"{record_id}.dat").is_file()
    ]
    return {
        "dataset_version": DATASET_VERSION,
        "physionet_page": PHYSIONET_PAGE,
        "physionet_s3_uri": PHYSIONET_S3_URI,
        "raw_dir": str(raw_dir),
        "records": len(record_ids),
        "headers": len(list(raw_dir.glob("*.hea"))),
        "signal_files": len(list(raw_dir.glob("*.dat"))),
        "missing_signal_records": missing_signal_files,
    }


def verify_official_checksums(raw_dir: Path) -> dict[str, Any]:
    """Hash every file listed by PhysioNet's unmodified SHA256SUMS.txt."""
    summary = validate_dataset_structure(raw_dir)
    entries: list[tuple[str, str]] = []
    for line_number, line in enumerate(
        (raw_dir / "SHA256SUMS.txt").read_text().splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            expected_hash, relative_name = line.split(maxsplit=1)
        except ValueError as exc:
            raise DatasetValidationError(
                f"invalid SHA256SUMS.txt line {line_number}: {line!r}"
            ) from exc
        entries.append((expected_hash.lower(), relative_name.lstrip("*")))

    missing: list[str] = []
    mismatched: list[str] = []
    for position, (expected_hash, relative_name) in enumerate(entries, start=1):
        path = raw_dir / relative_name
        if not path.is_file():
            missing.append(relative_name)
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected_hash:
            mismatched.append(relative_name)
        if position % 250 == 0 or position == len(entries):
            print(f"Verified {position}/{len(entries)} checksums", flush=True)
    if missing or mismatched:
        raise DatasetValidationError(
            f"official checksum verification failed; missing={missing[:10]}, "
            f"mismatched={mismatched[:10]}"
        )
    return summary | {"checksums_verified": len(entries)}


@dataclass(frozen=True)
class LeadAssessment:
    name: str
    cleaned: np.ndarray
    missing_mask: np.ndarray
    residual: np.ndarray
    r_peaks: np.ndarray
    noise_score: float
    details: dict[str, float]


def _fill_missing(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    signal = np.asarray(signal, dtype=np.float64)
    missing = ~np.isfinite(signal)
    finite_indices = np.flatnonzero(~missing)
    if finite_indices.size < 3:
        raise UnusableECGError("fewer than three finite samples")
    if missing.mean() > MAX_MISSING_FRACTION:
        raise UnusableECGError(
            f"missing fraction {missing.mean():.2%} exceeds "
            f"{MAX_MISSING_FRACTION:.0%}"
        )
    filled = signal.copy()
    if missing.any():
        filled[missing] = np.interp(
            np.flatnonzero(missing), finite_indices, signal[finite_indices]
        )
    return filled, missing


def _robust_amplitude(signal: np.ndarray) -> float:
    amplitude = float(np.percentile(signal, 95) - np.percentile(signal, 5))
    if not np.isfinite(amplitude) or amplitude <= np.finfo(float).eps:
        raise UnusableECGError("flat or negligible-amplitude signal")
    return amplitude


def _inter_rpeak_residual_noise(
    residual: np.ndarray,
    r_peaks: np.ndarray,
    sampling_rate: float,
    amplitude: float,
) -> float:
    """Median normalized residual RMS between adjacent R-peak regions."""
    guard = max(1, int(round(0.08 * sampling_rate)))
    interval_rms: list[float] = []
    for left_peak, right_peak in zip(r_peaks[:-1], r_peaks[1:]):
        start = int(left_peak) + guard
        stop = int(right_peak) - guard
        if stop <= start:
            continue
        section = residual[start:stop]
        if section.size:
            interval_rms.append(float(np.sqrt(np.mean(np.square(section)))))
    if not interval_rms:
        raise UnusableECGError("no usable inter-R-peak intervals")
    return float(np.median(interval_rms) / amplitude)


def _assess_lead(
    name: str,
    raw_signal: np.ndarray,
    sampling_rate: float,
) -> LeadAssessment:
    filled, missing = _fill_missing(raw_signal)
    amplitude = _robust_amplitude(filled)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cleaned = np.asarray(
            nk.ecg_clean(filled, sampling_rate=sampling_rate), dtype=np.float64
        )
        _, peak_info = nk.ecg_peaks(cleaned, sampling_rate=sampling_rate)
    r_peaks = np.asarray(peak_info["ECG_R_Peaks"], dtype=np.int64)
    if r_peaks.size < 3:
        raise UnusableECGError(f"only {r_peaks.size} R-peaks detected")

    residual = filled - cleaned
    residual_noise = _inter_rpeak_residual_noise(
        residual, r_peaks, sampling_rate, amplitude
    )
    rr_seconds = np.diff(r_peaks) / sampling_rate
    irregular_rr = float(
        np.mean((rr_seconds < MIN_RR_SECONDS) | (rr_seconds > MAX_RR_SECONDS))
    )

    differences = np.abs(np.diff(filled))
    flat_tolerance = max(np.finfo(float).eps, amplitude * 1e-7)
    flatline_fraction = float(np.mean(differences <= flat_tolerance))
    signal_min, signal_max = float(np.min(filled)), float(np.max(filled))
    clipping_fraction = float(
        max(np.mean(filled == signal_min), np.mean(filled == signal_max))
    )
    missing_fraction = float(missing.mean())

    # The residual term is the requested between-R-peaks noise calculation.
    # Penalties stop a flat, clipped, incomplete, or badly detected lead from
    # appearing artificially clean.
    noise_score = (
        residual_noise
        + 4.0 * missing_fraction
        + 2.0 * irregular_rr
        + 2.0 * flatline_fraction
        + clipping_fraction
    )
    details = {
        "residual_noise": residual_noise,
        "missing_fraction": missing_fraction,
        "irregular_rr_fraction": irregular_rr,
        "flatline_fraction": flatline_fraction,
        "clipping_fraction": clipping_fraction,
        "amplitude": amplitude,
    }
    return LeadAssessment(
        name=name,
        cleaned=cleaned,
        missing_mask=missing,
        residual=residual,
        r_peaks=r_peaks,
        noise_score=float(noise_score),
        details=details,
    )


def _adaptive_beat_noise_limit(noise_scores: np.ndarray) -> float:
    if noise_scores.size == 0:
        return MAX_BEAT_NOISE_RATIO
    median = float(np.median(noise_scores))
    mad = float(np.median(np.abs(noise_scores - median)))
    robust_limit = median + 6.0 * max(1.4826 * mad, 1e-6)
    return min(MAX_BEAT_NOISE_RATIO, max(robust_limit, median * 2.0))


def segment_record(
    record_path: str | Path,
    window_ms: tuple[int, int] = WINDOW_MS,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Choose the cleanest ECG lead and return filtered, aligned beats."""
    record = wfdb.rdrecord(str(record_path))
    sampling_rate = float(record.fs)
    ecg_names = [name for name in record.sig_name if "ECG" in name.upper()]
    if not ecg_names:
        raise MissingECGChannelError(
            f"no ECG channel; available channels: {record.sig_name}"
        )

    assessments: list[LeadAssessment] = []
    channel_errors: dict[str, str] = {}
    for name in ecg_names:
        raw = record.p_signal[:, record.sig_name.index(name)]
        try:
            assessments.append(_assess_lead(name, raw, sampling_rate))
        except Exception as exc:
            channel_errors[name] = f"{type(exc).__name__}: {exc}"
    if not assessments:
        raise UnusableECGError(f"all ECG channels unusable: {channel_errors}")

    selected = min(assessments, key=lambda assessment: assessment.noise_score)
    pre = int(round(window_ms[0] / 1000 * sampling_rate))
    post = int(round(window_ms[1] / 1000 * sampling_rate))
    beat_width = post - pre
    candidate_beats: list[np.ndarray] = []
    candidate_indices: list[int] = []
    candidate_noise: list[float] = []
    dropped_edge = 0
    dropped_gap = 0

    amplitude = selected.details["amplitude"]
    for peak in selected.r_peaks:
        start, stop = int(peak) + pre, int(peak) + post
        if start < 0 or stop > selected.cleaned.size:
            dropped_edge += 1
            continue
        if selected.missing_mask[start:stop].any():
            dropped_gap += 1
            continue
        beat_noise = float(
            np.sqrt(np.mean(np.square(selected.residual[start:stop]))) / amplitude
        )
        candidate_beats.append(selected.cleaned[start:stop])
        candidate_indices.append(int(peak))
        candidate_noise.append(beat_noise)

    noise_scores = np.asarray(candidate_noise, dtype=np.float64)
    noise_limit = _adaptive_beat_noise_limit(noise_scores)
    keep = noise_scores <= noise_limit
    if candidate_beats:
        beats = np.asarray(candidate_beats, dtype=np.float32)[keep]
        kept_indices = np.asarray(candidate_indices, dtype=np.int64)[keep]
    else:
        beats = np.empty((0, beat_width), dtype=np.float32)
        kept_indices = np.empty(0, dtype=np.int64)

    meta: dict[str, Any] = {
        "sampling_rate": sampling_rate,
        "lead_layout": "two_lead" if len(ecg_names) >= 2 else "single_lead",
        "available_ecg_channels": ecg_names,
        "selected_channel": selected.name,
        "selected_channel_noise": selected.noise_score,
        "channel_noise_scores": {
            assessment.name: assessment.noise_score for assessment in assessments
        },
        "channel_errors": channel_errors,
        "frac_missing": selected.details["missing_fraction"],
        "n_r_peaks_detected": int(selected.r_peaks.size),
        "n_beats_dropped_edge": dropped_edge,
        "n_beats_dropped_gap": dropped_gap,
        "n_beats_dropped_noise": int((~keep).sum()),
        "beat_noise_limit": noise_limit,
    }
    return beats, kept_indices, meta


def _compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _empty_log_row(
    subject_id: str,
    demographics: dict[str, str] | None,
) -> dict[str, Any]:
    demographics = demographics or {}
    return {field: "" for field in LOG_FIELDS} | {
        "ID": subject_id,
        "age_group": demographics.get("Age_group", ""),
        "device_code": demographics.get("Device", ""),
        "device_type": _device_type(demographics),
    }


def _device_type(demographics: dict[str, str] | None) -> str:
    """Map the official subject-info.csv Device code to its documented system."""
    code = (demographics or {}).get("Device", "")
    return {
        "0": "TFM_CNSystems",
        "1": "CNAP500_MP150",
    }.get(str(code), "unknown")


def _status_for(
    n_beats: int,
    meta: dict[str, Any],
    demographics: dict[str, str] | None,
) -> str:
    if n_beats == 0:
        return "dropped_no_usable_beats"
    if n_beats < MIN_USABLE_BEATS:
        return "low_yield"
    if meta["selected_channel_noise"] >= REVIEW_CHANNEL_NOISE:
        return "review_high_channel_noise"
    if meta["frac_missing"] >= DATA_GAP_THRESHOLD:
        return "review_data_gap"
    if meta["channel_errors"]:
        return "review_partial_channel_failure"
    if demographics is None:
        return "ok_metadata_missing"
    return "ok"


def _row_from_meta(
    subject_id: str,
    demographics: dict[str, str] | None,
    beats: np.ndarray,
    meta: dict[str, Any],
) -> dict[str, Any]:
    row = _empty_log_row(subject_id, demographics)
    row.update(
        {
            "lead_layout": meta["lead_layout"],
            "available_ecg_channels": "|".join(meta["available_ecg_channels"]),
            "selected_channel": meta["selected_channel"],
            "selected_channel_noise": f"{meta['selected_channel_noise']:.8f}",
            "channel_noise_scores": _compact_json(meta["channel_noise_scores"]),
            "channel_errors": _compact_json(meta["channel_errors"]),
            "n_r_peaks_detected": meta["n_r_peaks_detected"],
            "n_beats": len(beats),
            "n_beats_dropped_edge": meta["n_beats_dropped_edge"],
            "n_beats_dropped_gap": meta["n_beats_dropped_gap"],
            "n_beats_dropped_noise": meta["n_beats_dropped_noise"],
            "frac_missing": f"{meta['frac_missing']:.8f}",
            "has_data_gap": meta["frac_missing"] >= DATA_GAP_THRESHOLD,
            "status": _status_for(len(beats), meta, demographics),
        }
    )
    return row


def _save_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _segment_worker(
    task: tuple[str, Path, Path, dict[str, str] | None],
) -> tuple[dict[str, Any], str | None, float, float, int]:
    subject_id, raw_dir, staging_dir, demographics = task
    row = _empty_log_row(subject_id, demographics)
    signal_path = raw_dir / f"{subject_id}.dat"
    if not signal_path.is_file():
        row.update(
            status="dropped_missing_signal_file",
            error=f"official source signal is absent: {signal_path.name}",
        )
        return row, None, 0.0, 0.0, 0
    try:
        beats, r_indices, meta = segment_record(raw_dir / subject_id)
        row = _row_from_meta(subject_id, demographics, beats, meta)
        if len(beats) == 0:
            return row, None, 0.0, 0.0, 0
        values = beats.astype(np.float64, copy=False)
        _save_npz_atomic(
            staging_dir / f"{subject_id}.npz",
            beats=beats,
            r_indices=r_indices,
            meta_json=np.array(_compact_json(meta)),
        )
        return (
            row,
            str(row["device_type"]),
            float(values.sum()),
            float(np.square(values).sum()),
            values.size,
        )
    except MissingECGChannelError as exc:
        row.update(status="failed_missing_channel", error=str(exc))
    except UnusableECGError as exc:
        row.update(status="failed_unusable_ecg", error=str(exc))
    except Exception as exc:
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    return row, None, 0.0, 0.0, 0


def _load_demographics(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {
            str(int(row["ID"])).zfill(4): row
            for row in csv.DictReader(handle)
        }


def _write_log(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run_full_cohort(args: argparse.Namespace) -> list[dict[str, Any]]:
    dataset_summary = verify_official_checksums(args.raw_dir)
    subject_ids = _record_ids_from_manifest(args.raw_dir)
    print(json.dumps(dataset_summary, indent=2, sort_keys=True), flush=True)

    demographics = _load_demographics(args.metadata)
    staging_dir = args.output_dir / ".my_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (subject_id, args.raw_dir, staging_dir, demographics.get(subject_id))
        for subject_id in subject_ids
    ]

    rows: list[dict[str, Any]] = []
    group_sum: dict[str, float] = {}
    group_sumsq: dict[str, float] = {}
    group_count: dict[str, int] = {}
    worker_count = max(1, args.workers)

    if worker_count == 1:
        results = map(_segment_worker, tasks)
        executor = None
    else:
        executor = ProcessPoolExecutor(max_workers=worker_count)
        results = executor.map(_segment_worker, tasks, chunksize=1)
    try:
        for position, (row, group, total, sumsq, count) in enumerate(results, 1):
            rows.append(row)
            if group is not None:
                group_sum[group] = group_sum.get(group, 0.0) + total
                group_sumsq[group] = group_sumsq.get(group, 0.0) + sumsq
                group_count[group] = group_count.get(group, 0) + count
            if position == 1 or position % 25 == 0 or position == len(tasks):
                print(f"Segmented {position}/{len(tasks)}: {row['ID']}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown()

    normalization: dict[str, dict[str, float | int]] = {}
    for group, count in group_count.items():
        mean = group_sum[group] / count
        variance = max(group_sumsq[group] / count - mean**2, 0.0)
        std = float(np.sqrt(variance))
        if not np.isfinite(std) or std <= 0:
            raise RuntimeError(f"invalid standard deviation for {group}: {std}")
        normalization[group] = {"mean": mean, "std": std, "n_samples": count}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        subject_id = str(row["ID"])
        stage_path = staging_dir / f"{subject_id}.npz"
        output_path = args.output_dir / f"{subject_id}.npz"
        if not stage_path.exists():
            if output_path.exists():
                output_path.unlink()
            continue
        with np.load(stage_path, allow_pickle=False) as staged:
            beats = staged["beats"]
            r_indices = staged["r_indices"]
            meta = json.loads(str(staged["meta_json"]))
        normalization_group = str(row["device_type"])
        stats = normalization[normalization_group]
        normalized = (
            (beats.astype(np.float32) - stats["mean"]) / stats["std"]
        ).astype(np.float32)
        _save_npz_atomic(
            output_path,
            beats=normalized,
            r_indices=r_indices,
            selected_channel=np.array(meta["selected_channel"]),
            selected_channel_noise=np.array(meta["selected_channel_noise"]),
            channel_noise_scores_json=np.array(
                _compact_json(meta["channel_noise_scores"])
            ),
            device_type=np.array(normalization_group),
            lead_layout=np.array(meta["lead_layout"]),
            sampling_rate=np.array(meta["sampling_rate"]),
            frac_missing=np.array(meta["frac_missing"]),
            has_data_gap=np.array(meta["frac_missing"] >= DATA_GAP_THRESHOLD),
        )
        stage_path.unlink()
    try:
        staging_dir.rmdir()
    except OSError:
        pass

    _write_log(args.log_path, rows)
    args.stats_path.parent.mkdir(parents=True, exist_ok=True)
    args.stats_path.write_text(json.dumps(normalization, indent=2, sort_keys=True) + "\n")
    return rows


def _age_band(value: Any) -> str | None:
    if value in (None, ""):
        return None
    age_group = int(float(value))
    if 1 <= age_group <= 5:
        return "young_18_39"
    if 6 <= age_group <= 10:
        return "middle_40_64"
    if 11 <= age_group <= 15:
        return "older_65_plus"
    return None


def _spot_check_selection(rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    valid = [
        row
        for row in rows
        if str(row["status"]).startswith(("ok", "review"))
        or row["status"] == "low_yield"
    ]
    selected: list[tuple[str, dict[str, Any]]] = []
    device_types = sorted({str(row["device_type"]) for row in valid})
    for device in device_types:
        for age_band in ("young_18_39", "middle_40_64", "older_65_plus"):
            candidates = [
                row
                for row in valid
                if row["device_type"] == device
                and _age_band(row["age_group"]) == age_band
            ]
            if candidates:
                candidates.sort(key=lambda row: float(row["selected_channel_noise"]))
                selected.append(
                    (f"{device}/{age_band}", candidates[len(candidates) // 2])
                )
    noisiest = sorted(
        valid, key=lambda row: float(row["selected_channel_noise"]), reverse=True
    )
    selected.extend(("edge/high_channel_noise", row) for row in noisiest[:2])
    gaps = sorted(
        (row for row in valid if str(row["has_data_gap"]) == "True"),
        key=lambda row: float(row["frac_missing"]),
        reverse=True,
    )
    if gaps:
        selected.append(("edge/largest_data_gap", gaps[0]))

    unique: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()
    for reason, row in selected:
        if row["ID"] not in seen:
            unique.append((reason, row))
            seen.add(row["ID"])
    return unique


def create_spot_checks(
    rows: list[dict[str, Any]],
    output_dir: Path,
    plot_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Create one figure and one CSV spanning device, age, and edge cases."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selections = _spot_check_selection(rows)
    if not selections:
        raise RuntimeError("no successful records available for spot checking")

    columns = 2
    plot_rows = int(np.ceil(len(selections) / columns))
    figure, axes = plt.subplots(
        plot_rows, columns, figsize=(14, 3.4 * plot_rows), squeeze=False
    )
    report_rows: list[dict[str, Any]] = []
    for axis, (reason, row) in zip(axes.flat, selections):
        with np.load(output_dir / f"{row['ID']}.npz", allow_pickle=False) as result:
            beats = result["beats"]
            indices = result["r_indices"]
        template = np.median(beats, axis=0)
        correlations = [
            float(np.corrcoef(beat, template)[0, 1])
            for beat in beats
            if np.std(beat) > 0 and np.std(template) > 0
        ]
        template_correlation = float(np.median(correlations)) if correlations else 0.0
        finite = bool(np.isfinite(beats).all())
        aligned = len(beats) == len(indices)
        shape_ok = beats.ndim == 2 and beats.shape[1] == 600
        passed = (
            finite
            and aligned
            and shape_ok
            and template_correlation >= 0.80
            and float(row["selected_channel_noise"]) < REVIEW_CHANNEL_NOISE
        )
        positions = np.linspace(0, len(beats) - 1, min(12, len(beats)), dtype=int)
        axis.plot(beats[positions].T, color="#4c78a8", alpha=0.16, linewidth=0.8)
        axis.plot(template, color="#d62728", linewidth=1.7)
        axis.axvline(200, color="black", linestyle="--", alpha=0.35)
        axis.set_title(
            f"{row['ID']} | {row['device_type']} | age {row['age_group']}\n"
            f"{row['selected_channel']} | {reason} | "
            f"{'pass' if passed else 'review'}"
        )
        axis.set_xlabel("Samples relative to R peak (R = 200)")
        axis.set_ylabel("Normalized amplitude")
        report_rows.append(
            {
                "reason": reason,
                "ID": row["ID"],
                "age_group": row["age_group"],
                "device_type": row["device_type"],
                "selected_channel": row["selected_channel"],
                "selected_channel_noise": row["selected_channel_noise"],
                "n_beats": len(beats),
                "template_correlation": template_correlation,
                "qc_result": "pass" if passed else "review",
            }
        )
    for axis in axes.flat[len(selections) :]:
        axis.set_visible(False)
    figure.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)

    with report_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)

    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
    return {
        "subjects_attempted": len(rows),
        "status_counts": status_counts,
        "processed_files": len(list(output_dir.glob("*.npz"))),
        "total_retained_beats": sum(int(row["n_beats"] or 0) for row in rows),
        "beats_dropped_gap": sum(
            int(row["n_beats_dropped_gap"] or 0) for row in rows
        ),
        "beats_dropped_noise": sum(
            int(row["n_beats_dropped_noise"] or 0) for row in rows
        ),
        "ecg2_selected": sum(row["selected_channel"] == "ECG2" for row in rows),
        "spot_checks": len(report_rows),
        "spot_checks_for_review": [
            row["ID"] for row in report_rows if row["qc_result"] == "review"
        ],
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("my_data/raw"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("my_data/processed")
    )
    parser.add_argument(
        "--log-path", type=Path, default=Path("my_data/results/segmentation_log.csv")
    )
    parser.add_argument(
        "--stats-path", type=Path, default=Path("my_data/results/normalization_stats.json")
    )
    parser.add_argument(
        "--metadata", type=Path, default=Path("my_data/raw/subject-info.csv")
    )
    parser.add_argument(
        "--spot-check-plot", type=Path, default=Path("my_data/results/spot_checks.png")
    )
    parser.add_argument(
        "--spot-check-report", type=Path, default=Path("my_data/results/spot_checks.csv")
    )
    parser.add_argument(
        "--summary-path", type=Path, default=Path("my_data/results/segmentation_summary.json")
    )
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--skip-spot-check", action="store_true")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify every official SHA-256 checksum, then exit without processing",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.verify_only:
        print(
            json.dumps(
                verify_official_checksums(args.raw_dir), indent=2, sort_keys=True
            )
        )
        return 0

    rows = run_full_cohort(args)
    if args.skip_spot_check:
        status_counts: dict[str, int] = {}
        for row in rows:
            status = str(row["status"])
            status_counts[status] = status_counts.get(status, 0) + 1
        summary = {"subjects_attempted": len(rows), "status_counts": status_counts}
    else:
        summary = create_spot_checks(
            rows,
            args.output_dir,
            args.spot_check_plot,
            args.spot_check_report,
        )
    args.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 2 if any(str(row["status"]).startswith("failed") for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
