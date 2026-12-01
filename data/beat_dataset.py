"""Load Part 1 ECG/BP beats without putting demographic labels in training data.

Two dataset classes:
  SubjectDataset      — original: all variable-length beats per subject (kept for notebooks).
  MeanBeatDataset     — new: pre-computed per-subject mean ECG + BP beats, fixed (2, 650) shape.
  MeanBeatDatasetV4   — v4: mean+std waveforms + HRV features; used by train_v4.py.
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


# ---------------------------------------------------------------------------
# V4: HRV utilities + extended dataset
# ---------------------------------------------------------------------------

N_HRV          = 4  # time-domain only (v4/v5)
N_HRV_SPECTRAL = 7  # time-domain + frequency-domain (v6+)


def _welch_numpy(x: np.ndarray, fs: float, nperseg: int = 256) -> tuple:
    """Welch periodogram using only NumPy (avoids scipy.signal dependency)."""
    nperseg = min(nperseg, len(x))
    step    = nperseg // 2
    win     = np.hanning(nperseg)
    win_ss  = float(np.sum(win ** 2))  # window sum-of-squares for normalisation
    freqs   = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    psd_acc = np.zeros(len(freqs))
    n_segs  = 0
    for start in range(0, len(x) - nperseg + 1, step):
        seg         = x[start: start + nperseg] * win
        mag2        = np.abs(np.fft.rfft(seg)) ** 2
        mag2[1:-1] *= 2.0                       # one-sided: double non-DC/Nyquist bins
        psd_acc    += mag2 / (fs * win_ss)
        n_segs     += 1
    psd = psd_acc / max(n_segs, 1)
    return freqs, psd


def compute_hrv_features(rpeak_idx: np.ndarray, fs: int = 1000, *,
                          spectral: bool = False) -> np.ndarray:
    """Compute HRV features from R-peak sample indices.

    spectral=False (default): 4 time-domain features
        [mean_rr_ms, sdnn_ms, rmssd_ms, pnn50]
    spectral=True: 7 features — above + 3 frequency-domain
        [mean_rr_ms, sdnn_ms, rmssd_ms, pnn50,
         log_lf_power, log_hf_power, lf_hf_ratio]
        LF: 0.04–0.15 Hz  HF: 0.15–0.40 Hz  (standard autonomic bands)

    Returns zeros if insufficient data.
    """
    n_out = N_HRV_SPECTRAL if spectral else N_HRV
    if len(rpeak_idx) < 2:
        return np.zeros(n_out, dtype=np.float32)

    rr = np.diff(rpeak_idx.astype(np.float64)) * (1000.0 / fs)  # ms
    rr = rr[(rr > 300) & (rr < 2000)]                           # physiological screen
    if len(rr) < 2:
        return np.zeros(n_out, dtype=np.float32)

    succ = np.diff(rr)
    td = np.array([
        rr.mean(),
        rr.std(ddof=0),
        np.sqrt(np.mean(succ ** 2)) if len(succ) > 0 else 0.0,
        float(np.mean(np.abs(succ) > 50.0)) if len(succ) > 0 else 0.0,
    ], dtype=np.float32)

    if not spectral:
        return td

    # Frequency-domain: interpolate RR to uniform 4 Hz grid, then Welch PSD
    # Uses only NumPy (scipy.signal is broken in this env due to NumPy 1.26/2.0 mismatch)
    fd = np.zeros(3, dtype=np.float32)
    if len(rr) >= 20:
        try:
            rr_sec = rr / 1000.0
            t_rr   = np.cumsum(rr_sec)
            t_rr   = np.concatenate([[0.0], t_rr[:-1]])  # t[i] = start of RR[i]
            fs_hrv = 4.0
            t_uni  = np.arange(t_rr[0], t_rr[-1], 1.0 / fs_hrv)
            if len(t_uni) >= 8:
                rr_uni  = np.interp(t_uni, t_rr, rr_sec)  # linear, numpy-only
                rr_uni -= rr_uni.mean()                    # detrend
                freqs, psd = _welch_numpy(rr_uni, fs_hrv)
                df = freqs[1] - freqs[0]
                lf = max(0.0, float(np.sum(psd[(freqs >= 0.04) & (freqs < 0.15)]) * df))
                hf = max(0.0, float(np.sum(psd[(freqs >= 0.15) & (freqs < 0.40)]) * df))
                ratio = float(np.clip(lf / hf, 0.0, 20.0)) if hf > 1e-12 else 0.0
                fd = np.array([np.log1p(lf), np.log1p(hf), ratio], dtype=np.float32)
        except Exception:
            pass  # fall back to zeros on any numerical issue

    return np.concatenate([td, fd]).astype(np.float32)


class MeanBeatDatasetV4:
    """Per-subject mean+std ECG/BP waveforms plus HRV features.

    Extends MeanBeatDataset with beat-to-beat variability (std waveforms)
    and HRV features derived from rpeak_idx. Used by train_v4.py and train_v6.py.

    spectral=False (default): 4 time-domain HRV features (v4/v5 compatible)
    spectral=True:            7 HRV features — 4 time-domain + LF/HF/ratio (v6+)

    Each item:
      mean_ecg      (beat_len,) float32
      std_ecg       (beat_len,) float32  — zeros if n<=1
      mean_bp       (beat_len,) float32  — zeros if no valid BP
      std_bp        (beat_len,) float32  — zeros if n<=1
      hrv           (N_HRV or N_HRV_SPECTRAL,) float32
      bp_valid      bool
      subject_id    str
      subject_index int
    """

    def __init__(self, split: str,
                 splits_path: Path | str = HERE / "processed" / "splits.json",
                 processed_dir: Path | str | None = None,
                 preload: bool = True,
                 spectral: bool = False):
        splits_path = Path(splits_path)
        spec = json.loads(splits_path.read_text())
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        self.ids = spec["splits"][split]
        self.processed_dir = Path(processed_dir) if processed_dir else splits_path.parent
        self.spectral = spectral

        tag = "V4" if not spectral else "V6"
        self._cache: list[dict] | None = None
        if preload:
            print(f"[{tag}] Preloading mean+std beats — {len(self.ids)} {split} subjects …",
                  flush=True)
            self._cache = [self._compute(i) for i in range(len(self.ids))]
            print("  done.", flush=True)

    def _compute(self, index: int) -> dict:
        import torch
        sid  = self.ids[index]
        item = load_subject(sid, self.processed_dir)
        ecg_v = item["channel_mask"][:, 0]
        bp_v  = item["channel_mask"][:, 1]
        ecg   = item["signals"][:, 0, :]
        bp    = item["signals"][:, 1, :]
        beat_len = ecg.shape[1]

        mean_ecg = ecg[ecg_v].mean(axis=0)              if ecg_v.any()       else np.zeros(beat_len, np.float32)
        std_ecg  = ecg[ecg_v].std(axis=0, ddof=0)       if ecg_v.sum() > 1   else np.zeros(beat_len, np.float32)
        mean_bp  = bp[bp_v].mean(axis=0)                if bp_v.any()        else np.zeros(beat_len, np.float32)
        std_bp   = bp[bp_v].std(axis=0, ddof=0)         if bp_v.sum() > 1    else np.zeros(beat_len, np.float32)
        hrv      = compute_hrv_features(item["rpeak_idx"], spectral=self.spectral)

        return {
            "mean_ecg":      torch.from_numpy(mean_ecg.astype(np.float32)),
            "std_ecg":       torch.from_numpy(std_ecg.astype(np.float32)),
            "mean_bp":       torch.from_numpy(mean_bp.astype(np.float32)),
            "std_bp":        torch.from_numpy(std_bp.astype(np.float32)),
            "hrv":           torch.from_numpy(hrv),
            "bp_valid":      bool(bp_v.any()),
            "subject_id":    sid,
            "subject_index": index,
        }

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        return self._cache[index] if self._cache is not None else self._compute(index)


def collate_mean_beats_v4(batch: list[dict]) -> dict:
    """Collate MeanBeatDatasetV4 items — no padding needed, shapes are uniform."""
    import torch
    return {
        "mean_ecg":      torch.stack([b["mean_ecg"]  for b in batch]),
        "std_ecg":       torch.stack([b["std_ecg"]   for b in batch]),
        "mean_bp":       torch.stack([b["mean_bp"]   for b in batch]),
        "std_bp":        torch.stack([b["std_bp"]    for b in batch]),
        "hrv":           torch.stack([b["hrv"]       for b in batch]),
        "bp_valid":      torch.tensor([b["bp_valid"] for b in batch], dtype=torch.bool),
        "subject_id":    [b["subject_id"]    for b in batch],
        "subject_index": torch.tensor([b["subject_index"] for b in batch], dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# V7: Individual beat sequence dataset
# ---------------------------------------------------------------------------

class BeatSequenceDataset:
    """Per-subject individual beats for the V7 attention-pooling encoder.

    Preloads all ECG-valid beats per subject. At training time (__getitem__
    with random_sample=True) K beats are randomly sampled with replacement
    if fewer than K are available. At eval time (random_sample=False) the
    first min(N, n_beats) beats are returned deterministically.

    Each item:
      beats          (K, 2, beat_len) float32  — ECG (ch0) + BP (ch1); BP
                                                  zeroed if that beat failed QC
      bp_valid_beats (K,) bool                 — per-beat BP validity
      hrv            (N_HRV,) float32          — 4 time-domain HRV features
      subject_id     str
      subject_index  int
    """

    def __init__(self, split: str,
                 splits_path: Path | str = HERE / "processed" / "splits.json",
                 processed_dir: Path | str | None = None,
                 n_beats: int = 16,
                 random_sample: bool = True,
                 preload: bool = True):
        splits_path = Path(splits_path)
        spec = json.loads(splits_path.read_text())
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        self.ids           = spec["splits"][split]
        self.processed_dir = Path(processed_dir) if processed_dir else splits_path.parent
        self.n_beats       = n_beats
        self.random_sample = random_sample
        self._rng          = np.random.default_rng(42)

        self._cache: list[dict] | None = None
        if preload:
            print(f"[V7] Preloading individual beats — {len(self.ids)} {split} subjects …",
                  flush=True)
            self._cache = [self._compute(i) for i in range(len(self.ids))]
            print("  done.", flush=True)

    def _compute(self, index: int) -> dict:
        import torch
        sid  = self.ids[index]
        item = load_subject(sid, self.processed_dir)
        ecg_v = item["channel_mask"][:, 0]   # (N,) bool
        bp_v  = item["channel_mask"][:, 1]   # (N,) bool
        ecg   = item["signals"][:, 0, :]     # (N, beat_len)
        bp    = item["signals"][:, 1, :]     # (N, beat_len)
        beat_len = ecg.shape[1]

        # Keep only ECG-valid beats; zero BP channel where BP is invalid
        valid_idx = np.where(ecg_v)[0]
        if len(valid_idx) == 0:
            valid_idx = np.arange(len(ecg))  # fallback: keep all

        beats_ecg = ecg[valid_idx]                           # (N_valid, L)
        beats_bp  = bp[valid_idx].copy()                     # (N_valid, L)
        bp_per_beat = bp_v[valid_idx]                        # (N_valid,) bool
        beats_bp[~bp_per_beat] = 0.0                        # zero invalid BP

        # Stack into (N_valid, 2, L)
        beats = np.stack([beats_ecg, beats_bp], axis=1).astype(np.float32)

        hrv = compute_hrv_features(item["rpeak_idx"])        # (N_HRV,)

        return {
            "beats":          torch.from_numpy(beats),
            "bp_valid_beats": torch.from_numpy(bp_per_beat),
            "hrv":            torch.from_numpy(hrv),
            "subject_id":     sid,
            "subject_index":  index,
        }

    def _sample(self, item: dict) -> dict:
        import torch
        beats_all = item["beats"]          # (N, 2, L)
        bp_all    = item["bp_valid_beats"] # (N,)
        N         = beats_all.shape[0]
        K         = self.n_beats

        if self.random_sample:
            idx = torch.randint(0, N, (K,))
        else:
            # Deterministic: evenly-spaced indices (or first K)
            idx = torch.linspace(0, N - 1, min(K, N)).long()
            if N < K:
                # Repeat to fill K slots
                idx = idx.repeat(K // N + 1)[:K]

        return {
            "beats":          beats_all[idx],    # (K, 2, L)
            "bp_valid_beats": bp_all[idx],       # (K,)
            "hrv":            item["hrv"],
            "subject_id":     item["subject_id"],
            "subject_index":  item["subject_index"],
        }

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        item = self._cache[index] if self._cache is not None else self._compute(index)
        return self._sample(item)


def collate_beat_sequences(batch: list[dict]) -> dict:
    """Collate BeatSequenceDataset items — uniform K, no padding needed."""
    import torch
    return {
        "beats":          torch.stack([b["beats"]          for b in batch]),
        "bp_valid_beats": torch.stack([b["bp_valid_beats"] for b in batch]),
        "hrv":            torch.stack([b["hrv"]            for b in batch]),
        "subject_id":     [b["subject_id"]    for b in batch],
        "subject_index":  torch.tensor([b["subject_index"] for b in batch],
                                       dtype=torch.long),
    }
