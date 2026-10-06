"""
R-peak detection and beat segmentation for the ECG age-prediction project.

Everyone should use this instead of writing their own segmentation logic,
so all models train on identically-segmented heartbeats.

Usage:
    from data.segment_beats import segment_beats

    beats, r_indices = segment_beats('data/raw/0001')
"""

import wfdb
import neurokit2 as nk
import numpy as np


def segment_beats(record_path, fs=1000, window_ms=(-200, 400), lead='ECG1'):
    """
    Load a record, detect R-peaks, and segment fixed-length windows
    around each peak.

    Parameters
    ----------
    record_path : str, e.g. 'data/raw/0001' (no file extension)
    fs : int, sampling rate in Hz
    window_ms : tuple, (pre, post) window in milliseconds relative to each R-peak
    lead : str, preferred ECG channel name to use if present

    Returns
    -------
    beats : np.ndarray, shape (n_beats, window_length)
    r_indices : np.ndarray, sample indices of all detected R-peaks (unfiltered)
    meta : dict with:
        device_type    : 'two_lead' (ECG1/ECG2/NIBP) or 'single_lead' (ECG/NIBP)
        frac_missing   : fraction of samples in the chosen channel that were
                          NaN in the raw signal before cleaning
        n_beats_dropped_gap : beats skipped because their window overlapped
                          a raw NaN gap (nk.ecg_clean interpolates gaps, so a
                          beat built from one would be partly fabricated signal)
    """
    record = wfdb.rdrecord(record_path)

    # Different devices label the ECG channel differently:
    # 'ECG1'/'ECG2' (two-lead device) vs plain 'ECG' (single-lead device)
    if lead in record.sig_name:
        chosen_lead = lead
        device_type = 'two_lead'
    elif 'ECG' in record.sig_name:
        chosen_lead = 'ECG'
        device_type = 'single_lead'
    else:
        ecg_channels = [ch for ch in record.sig_name if 'ECG' in ch.upper()]
        if not ecg_channels:
            raise ValueError(f"No ECG channel found in {record_path}: {record.sig_name}")
        chosen_lead = ecg_channels[0]
        device_type = 'unknown'

    ecg = record.p_signal[:, record.sig_name.index(chosen_lead)]

    # Capture gaps in the RAW signal before nk.ecg_clean interpolates over
    # them — a beat window drawn from an interpolated gap is fabricated
    # signal, not a real heartbeat, and must not be treated as real data.
    raw_nan_mask = np.isnan(ecg)
    frac_missing = raw_nan_mask.mean()

    ecg_cleaned = nk.ecg_clean(ecg, sampling_rate=fs)
    _, rpeaks = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs)
    r_indices = rpeaks['ECG_R_Peaks']

    pre = int(window_ms[0] / 1000 * fs)
    post = int(window_ms[1] / 1000 * fs)

    beats = []
    n_beats_dropped_gap = 0
    for r in r_indices:
        if r + pre >= 0 and r + post < len(ecg_cleaned):
            if raw_nan_mask[r + pre: r + post].any():
                n_beats_dropped_gap += 1
                continue
            beats.append(ecg_cleaned[r + pre: r + post])

    meta = {
        'device_type': device_type,
        'frac_missing': frac_missing,
        'n_beats_dropped_gap': n_beats_dropped_gap,
    }

    return np.array(beats), r_indices, meta


if __name__ == "__main__":
    beats, r_indices, meta = segment_beats('data/raw/0001')
    print(f"Detected {len(r_indices)} R-peaks")
    print(f"Segmented {len(beats)} usable beats")
    print(f"Each beat shape: {beats[0].shape}")
    print(f"Meta: {meta}")