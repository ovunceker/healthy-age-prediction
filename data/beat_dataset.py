"""Load Part 1 ECG/BP beats without putting demographic labels in training data.

Two dataset classes:
  SubjectDataset   — original: all variable-length beats per subject (kept for notebooks).
  MeanBeatDataset  — new: pre-computed per-subject mean ECG + BP beats, fixed (2, 650) shape.
                     Mathematically equivalent to training on all beats (identical gradients)
                     but 100–1000x faster. Use this for the encoder-decoder architecture.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _restore(z, channel: str) -> np.ndarray:
    values = z[channel].astype(np.float32)
    if channel == "ecg":
        values = values * np.where(z["ecg_flip"], -1.0, 1.0)[:, None]
    return values * z[f"{channel}_std"][:, None] + z[f"{channel}_mean"][:, None]


def load_subject(subject_id: str, processed_dir: Path | str = HERE / "processed",
                 *, normalized: bool = True, bp_policy: str = "mask",
                 mask_dir: Path | str | None = None) -> dict:
    """Return aligned (N,2,650) signals, valid-channel mask and identifiers.

    bp_policy='mask' marks beats whose reconstructed BP is implausible while
    retaining their ECG. 'all' does not apply the plausibility screen.
    Labels are intentionally absent; join by subject_id for post-training probes.
    """
    if bp_policy not in ("mask", "all"):
        raise ValueError("bp_policy must be 'mask' or 'all'")
    if mask_dir is not None and bp_policy != "mask":
        raise ValueError("Saved masks use bp_policy='mask'")
    sid = str(subject_id).zfill(4)
    with np.load(Path(processed_dir) / f"{sid}.npz", allow_pickle=False) as z:
        required = {"ecg", "bp", "rpeak_idx", "ecg_mean", "ecg_std",
                    "bp_mean", "bp_std", "ecg_flip"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"{sid}: missing NPZ arrays {sorted(missing)}")
        ecg = z["ecg"].astype(np.float32)
        bp = z["bp"].astype(np.float32)
        if ecg.ndim != 2 or bp.shape != ecg.shape:
            raise ValueError(f"{sid}: ECG/BP shapes differ: {ecg.shape}, {bp.shape}")
        bp_raw = _restore(z, "bp")
        if not normalized:
            ecg = _restore(z, "ecg")
            bp = bp_raw
        rpeaks = z["rpeak_idx"].astype(np.int64)
    signals = np.stack((ecg, bp), axis=1)
    finite = np.isfinite(signals).all(axis=2)
    valid = finite.copy()
    if bp_policy == "mask":
        # Conservative technical screen, not a clinical blood-pressure label.
        low = np.min(bp_raw, axis=1)
        high = np.max(bp_raw, axis=1)
        valid[:, 1] &= (low >= 20) & (high <= 250) & ((high - low) >= 5)
    if mask_dir is not None:
        saved = np.load(Path(mask_dir) / f"{sid}.npy", allow_pickle=False)
        if saved.dtype != np.bool_ or saved.shape != valid.shape:
            raise ValueError(f"{sid}: saved channel mask must be bool with shape {valid.shape}")
        if not np.array_equal(saved, valid):
            raise ValueError(f"{sid}: saved channel mask differs from current data/QC rule")
        valid = saved
    signals[~np.isfinite(signals)] = 0.0
    return {"signals": signals, "channel_mask": valid,
            "rpeak_idx": rpeaks, "subject_id": sid}


class SubjectDataset:
    """One item per person; supports variable numbers of beats per person."""

    def __init__(self, split: str, splits_path: Path | str = HERE / "processed" / "splits.json",
                 processed_dir: Path | str | None = None, bp_policy: str = "mask",
                 mask_dir: Path | str | None = None):
        splits_path = Path(splits_path)
        spec = json.loads(splits_path.read_text())
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        self.ids = spec["splits"][split]
        self.processed_dir = Path(processed_dir) if processed_dir else splits_path.parent
        self.bp_policy = bp_policy
        self.mask_dir = mask_dir

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        item = load_subject(self.ids[index], self.processed_dir,
                            bp_policy=self.bp_policy, mask_dir=self.mask_dir)
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Install PyTorch to return ready-to-use tensors") from exc
        return {"signals": torch.from_numpy(item["signals"]),
                "channel_mask": torch.from_numpy(item["channel_mask"]),
                "rpeak_idx": torch.from_numpy(item["rpeak_idx"]),
                "subject_id": item["subject_id"],
                "subject_index": index}


class MeanBeatDataset:
    """Per-subject mean ECG and BP beats — fixed (2, 650) shape, no padding.

    Each item contains:
      mean_ecg      (beat_len,) float32  — mean over valid z-normalised ECG beats
      mean_bp       (beat_len,) float32  — mean over valid z-normalised BP beats;
                                           zeros if the subject has no valid BP
      bp_valid      bool                 — True if at least one BP beat passed QC
      subject_id    str
      subject_index int                  — position in this split's ID list
    """

    def __init__(self, split: str,
                 splits_path: Path | str = HERE / "processed" / "splits.json",
                 processed_dir: Path | str | None = None,
                 preload: bool = True):
        splits_path = Path(splits_path)
        spec = json.loads(splits_path.read_text())
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        self.ids = spec["splits"][split]
        self.processed_dir = Path(processed_dir) if processed_dir else splits_path.parent

        self._cache: list[dict] | None = None
        if preload:
            print(f"Preloading mean beats — {len(self.ids)} {split} subjects …",
                  flush=True)
            self._cache = [self._compute(i) for i in range(len(self.ids))]
            print("  done.", flush=True)

    def _compute(self, index: int) -> dict:
        import torch
        sid  = self.ids[index]
        item = load_subject(sid, self.processed_dir)
        ecg_v = item["channel_mask"][:, 0]   # (N,) bool — valid ECG beats
        bp_v  = item["channel_mask"][:, 1]   # (N,) bool — valid BP beats
        ecg   = item["signals"][:, 0, :]     # (N, 650)
        bp    = item["signals"][:, 1, :]     # (N, 650)

        beat_len  = ecg.shape[1]
        mean_ecg  = ecg[ecg_v].mean(axis=0) if ecg_v.any() else np.zeros(beat_len, np.float32)
        mean_bp   = bp[bp_v].mean(axis=0)   if bp_v.any()  else np.zeros(beat_len, np.float32)

        return {
            "mean_ecg":      torch.from_numpy(mean_ecg.astype(np.float32)),
            "mean_bp":       torch.from_numpy(mean_bp.astype(np.float32)),
            "bp_valid":      bool(bp_v.any()),
            "subject_id":    sid,
            "subject_index": index,
        }

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        return self._cache[index] if self._cache is not None else self._compute(index)


def collate_mean_beats(batch: list[dict]) -> dict:
    """Collate MeanBeatDataset items — no padding needed, shapes are uniform."""
    import torch
    return {
        "mean_ecg":      torch.stack([b["mean_ecg"] for b in batch]),           # (B, 650)
        "mean_bp":       torch.stack([b["mean_bp"]  for b in batch]),           # (B, 650)
        "bp_valid":      torch.tensor([b["bp_valid"] for b in batch], dtype=torch.bool),  # (B,)
        "subject_id":    [b["subject_id"]    for b in batch],
        "subject_index": torch.tensor([b["subject_index"] for b in batch], dtype=torch.long),
    }


def collate_subjects(batch: list[dict]) -> dict:
    """Pad variable-length subjects for a PyTorch DataLoader batch.

    Padding is zero for signals, False for channel_mask, and -1 for
    rpeak_idx. beat_mask identifies real beats; lengths records their counts.
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    import torch
    from torch.nn.utils.rnn import pad_sequence

    signals = pad_sequence([item["signals"] for item in batch], batch_first=True)
    channel_mask = pad_sequence([item["channel_mask"] for item in batch],
                                batch_first=True, padding_value=False)
    rpeak_idx = pad_sequence([item["rpeak_idx"] for item in batch],
                             batch_first=True, padding_value=-1)
    lengths = torch.tensor([item["signals"].shape[0] for item in batch],
                           dtype=torch.long)
    beat_mask = torch.arange(signals.shape[1]).unsqueeze(0) < lengths.unsqueeze(1)
    return {"signals": signals, "channel_mask": channel_mask,
            "rpeak_idx": rpeak_idx, "beat_mask": beat_mask, "lengths": lengths,
            "subject_id": [item["subject_id"] for item in batch],
            "subject_index": torch.tensor([item["subject_index"] for item in batch],
                                          dtype=torch.long)}
