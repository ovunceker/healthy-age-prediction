from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _restore(z, channel: str) -> np.ndarray:
    values = z[channel].astype(np.float32)
    if channel == 'ecg':
        values = values * np.where(z['ecg_flip'], -1.0, 1.0)[:, None]
    return values * z[f'{channel}_std'][:, None] + z[f'{channel}_mean'][:, None]


def load_subject(subject_id: str, processed_dir: Path | str, *,
                 normalized: bool = True, bp_policy: str = 'mask') -> dict:
    if bp_policy not in ('mask', 'all'):
        raise ValueError("bp_policy must be 'mask' or 'all'")
    sid = str(subject_id).zfill(4)
    with np.load(Path(processed_dir) / f'{sid}.npz', allow_pickle=False) as z:
        required = {'ecg', 'bp', 'rpeak_idx', 'ecg_mean', 'ecg_std',
                    'bp_mean', 'bp_std', 'ecg_flip'}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f'{sid}: missing NPZ arrays {sorted(missing)}')
        ecg = z['ecg'].astype(np.float32)
        bp  = z['bp'].astype(np.float32)
        if ecg.ndim != 2 or bp.shape != ecg.shape:
            raise ValueError(f'{sid}: ECG/BP shapes differ: {ecg.shape}, {bp.shape}')
        bp_raw = _restore(z, 'bp')
        if not normalized:
            ecg = _restore(z, 'ecg')
            bp  = bp_raw
        rpeaks = z['rpeak_idx'].astype(np.int64)
    signals = np.stack((ecg, bp), axis=1)
    finite  = np.isfinite(signals).all(axis=2)
    valid   = finite.copy()
    if bp_policy == 'mask':
        low  = np.min(bp_raw, axis=1)
        high = np.max(bp_raw, axis=1)
        valid[:, 1] &= (low >= 20) & (high <= 250) & ((high - low) >= 5)
    signals[~np.isfinite(signals)] = 0.0
    return {'signals': signals, 'channel_mask': valid,
            'rpeak_idx': rpeaks, 'subject_id': sid}


N_HRV = 4


def compute_hrv_features(rpeak_idx: np.ndarray, fs: int = 1000) -> np.ndarray:
    if len(rpeak_idx) < 2:
        return np.zeros(N_HRV, dtype=np.float32)
    rr   = np.diff(rpeak_idx.astype(np.float64)) * (1000.0 / fs)
    rr   = rr[(rr > 300) & (rr < 2000)]
    if len(rr) < 2:
        return np.zeros(N_HRV, dtype=np.float32)
    succ = np.diff(rr)
    return np.array([
        rr.mean(),
        rr.std(ddof=0),
        np.sqrt(np.mean(succ ** 2)) if len(succ) > 0 else 0.0,
        float(np.mean(np.abs(succ) > 50.0)) if len(succ) > 0 else 0.0,
    ], dtype=np.float32)


class BeatSequenceDataset:
    def __init__(self, split: str, splits_path: Path | str,
                 processed_dir: Path | str,
                 n_beats: int = 16, random_sample: bool = True,
                 preload: bool = True):
        splits_path = Path(splits_path)
        spec = json.loads(splits_path.read_text())
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be train, val or test')
        self.ids           = spec['splits'][split]
        self.processed_dir = Path(processed_dir)
        self.n_beats       = n_beats
        self.random_sample = random_sample
        self._rng          = np.random.default_rng(42)
        self._cache: list[dict] | None = None
        if preload:
            print(f'[V7] Preloading individual beats — {len(self.ids)} {split} subjects …',
                  flush=True)
            self._cache = [self._compute(i) for i in range(len(self.ids))]
            print('  done.', flush=True)

    def _compute(self, index: int) -> dict:
        import torch
        sid  = self.ids[index]
        item = load_subject(sid, self.processed_dir)
        ecg_v = item['channel_mask'][:, 0]
        bp_v  = item['channel_mask'][:, 1]
        ecg   = item['signals'][:, 0, :]
        bp    = item['signals'][:, 1, :]
        valid_idx = np.where(ecg_v)[0]
        if len(valid_idx) == 0:
            valid_idx = np.arange(len(ecg))
        beats_ecg   = ecg[valid_idx]
        beats_bp    = bp[valid_idx].copy()
        bp_per_beat = bp_v[valid_idx]
        beats_bp[~bp_per_beat] = 0.0
        beats = np.stack([beats_ecg, beats_bp], axis=1).astype(np.float32)
        hrv   = compute_hrv_features(item['rpeak_idx'])
        return {'beats': torch.from_numpy(beats),
                'bp_valid_beats': torch.from_numpy(bp_per_beat),
                'hrv': torch.from_numpy(hrv),
                'subject_id': sid, 'subject_index': index}

    def _sample(self, item: dict) -> dict:
        import torch
        beats_all = item['beats']
        bp_all    = item['bp_valid_beats']
        N = beats_all.shape[0]
        K = self.n_beats
        if self.random_sample:
            idx = torch.randint(0, N, (K,))
        else:
            idx = torch.linspace(0, N - 1, min(K, N)).long()
            if N < K:
                idx = idx.repeat(K // N + 1)[:K]
        return {'beats': beats_all[idx], 'bp_valid_beats': bp_all[idx],
                'hrv': item['hrv'], 'subject_id': item['subject_id'],
                'subject_index': item['subject_index']}

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict:
        item = self._cache[index] if self._cache is not None else self._compute(index)
        return self._sample(item)


def collate_beat_sequences(batch: list[dict]) -> dict:
    import torch
    return {
        'beats':          torch.stack([b['beats']          for b in batch]),
        'bp_valid_beats': torch.stack([b['bp_valid_beats'] for b in batch]),
        'hrv':            torch.stack([b['hrv']            for b in batch]),
        'subject_id':     [b['subject_id']    for b in batch],
        'subject_index':  torch.tensor([b['subject_index'] for b in batch],
                                       dtype=torch.long),
    }
