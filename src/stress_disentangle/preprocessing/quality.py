"""Modality-specific Signal Quality Index (SQI) assessment."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def compute_bvp_sqi(bvp_win: np.ndarray, fs: float = 64.0) -> float:
    """Compute BVP quality in [0, 1] via cardiac spectral SNR and flatline/spike checks."""
    x = np.asarray(bvp_win, dtype=np.float64)
    if len(x) < int(4 * fs) or not np.all(np.isfinite(x)):
        return 0.0
    std = float(np.std(x))
    if std < 1e-4:
        return 0.0

    # Clipping / extreme impulse check
    mad = float(np.median(np.abs(x - np.median(x)))) + 1e-8
    spike_frac = float(np.mean(np.abs(x - np.median(x)) > 12.0 * mad))
    if spike_frac > 0.15:
        return 0.05

    nperseg = min(len(x), int(10 * fs))
    freqs, psd = welch(x, fs=fs, nperseg=nperseg)
    cardiac_mask = (freqs >= 0.7) & (freqs <= 3.5)   # 42 - 210 bpm
    total_mask = (freqs >= 0.4) & (freqs <= 10.0)
    p_cardiac = float(np.trapezoid(psd[cardiac_mask], freqs[cardiac_mask])) if np.any(cardiac_mask) else 0.0
    p_total = float(np.trapezoid(psd[total_mask], freqs[total_mask])) + 1e-12
    snr_ratio = np.clip(p_cardiac / p_total, 0.0, 1.0)

    # Zero-crossing rate sanity (human pulse ~0.7 to 3.5 Hz -> ~1.4 to 7 crossings/sec)
    centered = x - np.median(x)
    zc_hz = float(np.sum(np.diff(np.signbit(centered)))) / (2.0 * (len(x) / fs))
    zc_ok = 1.0 if 0.5 <= zc_hz <= 4.5 else max(0.2, 1.0 - 0.3 * abs(zc_hz - 2.0))

    sqi = float(np.clip(0.75 * snr_ratio + 0.25 * zc_ok - 2.0 * spike_frac, 0.0, 1.0))
    return sqi


def compute_eda_sqi(eda_win: np.ndarray, fs: float = 4.0) -> float:
    """Compute EDA quality in [0, 1] via range, jump discontinuity, and flatline checks."""
    x = np.asarray(eda_win, dtype=np.float64)
    if len(x) < int(4 * fs) or not np.all(np.isfinite(x)):
        return 0.0
    in_range = float(np.mean((x >= 0.01) & (x <= 100.0)))
    # Sudden step artifacts > 2.5 uS per 0.25s sample indicate electrode disconnection
    diffs = np.abs(np.diff(x)) * fs  # uS/s
    jump_frac = float(np.mean(diffs > 10.0))
    flat_penalty = 0.4 if float(np.std(x)) < 1e-5 else 0.0
    return float(np.clip(in_range - 2.5 * jump_frac - flat_penalty, 0.0, 1.0))


def compute_temp_sqi(temp_win: np.ndarray, fs: float = 4.0) -> float:
    """Compute wrist skin temperature quality in [0, 1]."""
    x = np.asarray(temp_win, dtype=np.float64)
    if len(x) < int(4 * fs) or not np.all(np.isfinite(x)):
        return 0.0
    in_range = float(np.mean((x >= 20.0) & (x <= 42.0)))
    jump_frac = float(np.mean(np.abs(np.diff(x)) > 1.0))
    return float(np.clip(in_range - 3.0 * jump_frac, 0.0, 1.0))


def compute_acc_sqi(acc_win: np.ndarray) -> float:
    """Compute 3-axis accelerometer quality in [0, 1]."""
    x = np.asarray(acc_win, dtype=np.float64)
    if x.ndim != 2 or len(x) < 16 or not np.all(np.isfinite(x)):
        return 0.0
    mag = np.linalg.norm(x, axis=1)
    in_range = float(np.mean((mag >= 0.2) & (mag <= 8.0)))
    return float(np.clip(in_range, 0.0, 1.0))


def compute_window_sqi(
    bvp_win: np.ndarray,
    eda_win: np.ndarray,
    temp_win: np.ndarray,
    acc_win: np.ndarray,
    bvp_hz: float = 64.0,
    eda_hz: float = 4.0,
    temp_hz: float = 4.0,
) -> dict[str, float]:
    """Compute per-modality and composite SQI dictionary for one 60s window."""
    s_bvp = compute_bvp_sqi(bvp_win, fs=bvp_hz)
    s_eda = compute_eda_sqi(eda_win, fs=eda_hz)
    s_temp = compute_temp_sqi(temp_win, fs=temp_hz)
    s_acc = compute_acc_sqi(acc_win)
    composite = 0.40 * s_bvp + 0.25 * s_eda + 0.15 * s_temp + 0.20 * s_acc
    return {
        "sqi_bvp": float(s_bvp),
        "sqi_eda": float(s_eda),
        "sqi_temp": float(s_temp),
        "sqi_acc": float(s_acc),
        "sqi_composite": float(composite),
    }
