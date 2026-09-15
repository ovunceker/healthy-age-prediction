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
    r_indices : np.ndarray, sample indices of detected R-peaks
    """
    record = wfdb.rdrecord(record_path)

    # Different devices label the ECG channel differently:
    # 'ECG1'/'ECG2' (two-lead device) vs plain 'ECG' (single-lead device)
    if lead in record.sig_name:
        chosen_lead = lead
    elif 'ECG' in record.sig_name:
        chosen_lead = 'ECG'
    else:
        ecg_channels = [ch for ch in record.sig_name if 'ECG' in ch.upper()]
        if not ecg_channels:
            raise ValueError(f"No ECG channel found in {record_path}: {record.sig_name}")
        chosen_lead = ecg_channels[0]

    ecg = record.p_signal[:, record.sig_name.index(chosen_lead)]

    ecg_cleaned = nk.ecg_clean(ecg, sampling_rate=fs)
    _, rpeaks = nk.ecg_peaks(ecg_cleaned, sampling_rate=fs)
    r_indices = rpeaks['ECG_R_Peaks']

    pre = int(window_ms[0] / 1000 * fs)
    post = int(window_ms[1] / 1000 * fs)

    beats = []
    for r in r_indices:
        if r + pre >= 0 and r + post < len(ecg_cleaned):
            beats.append(ecg_cleaned[r + pre: r + post])

    return np.array(beats), r_indices


if __name__ == "__main__":
    beats, r_indices = segment_beats('data/raw/0001')
    print(f"Detected {len(r_indices)} R-peaks")
    print(f"Segmented {len(beats)} usable beats")
    print(f"Each beat shape: {beats[0].shape}")