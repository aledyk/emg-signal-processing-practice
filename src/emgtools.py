"""
emgtools.py - small, well-commented helper functions for EMG analysis.

Everything here uses only NumPy, SciPy and pandas. The functions are short on
purpose, so you can open this file and read exactly what each step does.

Typical EMG pipeline (the order used in the notebooks):
    1. load the raw signal
    2. remove the DC offset and filter (band-pass, optional notch)
    3. rectify (absolute value)
    4. smooth into an "envelope" (how active the muscle is over time)
    5. compute features (numbers that summarise a stretch of signal)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal


# ---------------------------------------------------------------------------
# 1. Loading data
# ---------------------------------------------------------------------------

def load_physionet_emg(record, data_dir):
    """Load one record of the PhysioNet "Examples of Electromyograms" database.

    Each record has two files:
      - <record>.hea : a small text header (sampling rate, gain, ...)
      - <record>.dat : the raw samples, stored as 16-bit integers

    Parameters
    ----------
    record : str
        "emg_healthy", "emg_myopathy" or "emg_neuropathy".
    data_dir : str or Path
        Folder that contains the .hea and .dat files.

    Returns
    -------
    emg_mv : np.ndarray
        The signal in millivolts.
    fs : float
        Sampling frequency in Hz.
    """
    data_dir = Path(data_dir)
    header_lines = (data_dir / f"{record}.hea").read_text().splitlines()

    # First line looks like: "emg_healthy 1 4000 50860"
    #   name, number of signals, sampling frequency, number of samples
    first = header_lines[0].split()
    fs = float(first[2])

    # Second line looks like: "emg_healthy.dat 16 10000/mV 16 0 ..."
    #   file name, storage format (16-bit), gain (ADC units per mV), ...
    second = header_lines[1].split()
    gain = float(second[2].split("/")[0])
    baseline = float(second[4]) if len(second) > 4 else 0.0

    # Read the raw integers ("<i2" = little-endian 16-bit signed integer)
    raw = np.fromfile(data_dir / f"{record}.dat", dtype="<i2").astype(float)

    # Convert ADC units -> millivolts
    emg_mv = (raw - baseline) / gain
    return emg_mv, fs


def load_uci_gesture_file(path):
    """Load one file of the UCI "EMG data for gestures" dataset.

    Each file is a text table with 10 columns:
      time (ms), channel1 ... channel8, class (gesture label)

    Returns a pandas DataFrame with columns:
      "time_ms", "ch1" ... "ch8", "label"
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    # The first row is a text header; turning everything into numbers makes the
    # header row become NaN, and then we drop it.
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    df.columns = ["time_ms"] + [f"ch{i}" for i in range(1, 9)] + ["label"]
    df["label"] = df["label"].astype(int)
    return df


def estimate_fs_from_time(time_ms):
    """Estimate the sampling frequency (Hz) from a time column in milliseconds."""
    dt_ms = np.median(np.diff(np.asarray(time_ms, dtype=float)))
    return 1000.0 / dt_ms


def find_uci_files(uci_dir):
    """Return a sorted list of all data files of the UCI gestures dataset.

    The zip unpacks into one folder per subject (01, 02, ... 36), each with
    two recordings. We look for every .txt file except README files.
    """
    files = [p for p in Path(uci_dir).rglob("*.txt") if "readme" not in p.name.lower()]
    return sorted(files)


# ---------------------------------------------------------------------------
# 2. Filtering
# ---------------------------------------------------------------------------

def bandpass(x, fs, low_hz, high_hz, order=4):
    """Zero-phase Butterworth band-pass filter.

    - "Butterworth": a smooth filter with no ripple in the pass band.
    - "zero-phase" (sosfiltfilt): the signal is filtered forwards and
      backwards, so the waves are not shifted in time.

    The high cut-off is capped just below the Nyquist frequency (fs / 2),
    because a digital filter cannot go above it.
    """
    nyquist = fs / 2.0
    high_hz = min(high_hz, 0.95 * nyquist)
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def notch(x, fs, f0=60.0, quality=30.0):
    """Remove power-line noise (60 Hz in the Americas, 50 Hz in Europe/Argentina)."""
    if f0 >= fs / 2.0:
        return x  # the line frequency is above Nyquist, nothing to remove
    b, a = signal.iirnotch(f0, quality, fs=fs)
    return signal.filtfilt(b, a, x, axis=0)


def lowpass(x, fs, cutoff_hz, order=4):
    """Zero-phase Butterworth low-pass filter."""
    sos = signal.butter(order, cutoff_hz, btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


# ---------------------------------------------------------------------------
# 3. Rectification and envelope
# ---------------------------------------------------------------------------

def rectify(x):
    """Full-wave rectification: flip the negative half of the signal up."""
    return np.abs(x)


def envelope(x, fs, cutoff_hz=5.0):
    """Linear envelope = rectify, then low-pass filter.

    A cut-off of a few Hz keeps the slow "how hard is the muscle working"
    shape and removes the fast spikes of individual motor units.
    """
    return lowpass(rectify(x), fs, cutoff_hz)


def moving_rms(x, fs, window_ms=100):
    """Moving root-mean-square: another common way to get an envelope."""
    n = max(1, int(round(window_ms / 1000.0 * fs)))
    kernel = np.ones(n) / n
    if np.ndim(x) == 1:
        return np.sqrt(np.convolve(x ** 2, kernel, mode="same"))
    return np.column_stack(
        [np.sqrt(np.convolve(x[:, c] ** 2, kernel, mode="same")) for c in range(x.shape[1])]
    )


# ---------------------------------------------------------------------------
# 4. Features (one number per window and per channel)
# ---------------------------------------------------------------------------

def mav(x):
    """Mean absolute value: average size of the signal."""
    return np.mean(np.abs(x))


def rms(x):
    """Root mean square: related to signal power / muscle effort."""
    return np.sqrt(np.mean(x ** 2))


def waveform_length(x):
    """Waveform length: total 'distance travelled' by the signal (complexity)."""
    return np.sum(np.abs(np.diff(x)))


def zero_crossings(x, threshold=0.0):
    """Number of times the signal crosses zero (a rough frequency measure).

    The threshold ignores tiny crossings caused by noise.
    """
    x = np.asarray(x)
    crosses = (x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) >= threshold)
    return int(np.sum(crosses))


def spectrum(x, fs, nperseg=1024):
    """Power spectral density with Welch's method (averaged FFTs)."""
    nperseg = min(nperseg, len(x))
    return signal.welch(x, fs=fs, nperseg=nperseg)


def median_frequency(x, fs):
    """Frequency that splits the power spectrum in two equal halves.

    It drops with muscle fatigue and differs between myopathic and
    neuropathic EMG, which is why it is popular in EMG research.
    """
    f, pxx = spectrum(x, fs)
    cumulative = np.cumsum(pxx)
    return float(f[np.searchsorted(cumulative, cumulative[-1] / 2.0)])


def mean_frequency(x, fs):
    """Power-weighted average frequency of the spectrum."""
    f, pxx = spectrum(x, fs)
    return float(np.sum(f * pxx) / np.sum(pxx))


def basic_features(x, fs):
    """Return a dictionary with the main features of a 1-channel segment."""
    return {
        "MAV": mav(x),
        "RMS": rms(x),
        "WL": waveform_length(x),
        "ZC": zero_crossings(x),
        "median_freq_Hz": median_frequency(x, fs),
        "mean_freq_Hz": mean_frequency(x, fs),
    }


# ---------------------------------------------------------------------------
# 5. Windowing (for gesture classification)
# ---------------------------------------------------------------------------

def window_features(emg, labels, fs, window_ms=200, step_ms=100):
    """Cut a multichannel recording into overlapping windows and compute
    time-domain features (MAV, RMS, WL, ZC) for every channel.

    Parameters
    ----------
    emg : array, shape (n_samples, n_channels)
    labels : array, shape (n_samples,)  gesture label of each sample
    window_ms, step_ms : window length and how far each new window moves

    Returns
    -------
    X : array, shape (n_windows, n_channels * 4)  the features
    y : array, shape (n_windows,)                  one label per window
    names : list of feature names (e.g. "ch1_RMS")

    Windows that contain more than one gesture are skipped, so every window
    has a clean label.
    """
    win = int(round(window_ms / 1000.0 * fs))
    step = int(round(step_ms / 1000.0 * fs))
    n_samples, n_channels = emg.shape

    names = [f"ch{c + 1}_{f}" for c in range(n_channels) for f in ("MAV", "RMS", "WL", "ZC")]
    X, y = [], []
    for start in range(0, n_samples - win + 1, step):
        seg_labels = labels[start:start + win]
        if np.any(seg_labels != seg_labels[0]):
            continue  # gesture changed inside this window
        seg = emg[start:start + win]
        row = []
        for c in range(n_channels):
            ch = seg[:, c]
            row += [mav(ch), rms(ch), waveform_length(ch), zero_crossings(ch)]
        X.append(row)
        y.append(seg_labels[0])
    return np.array(X), np.array(y), names
