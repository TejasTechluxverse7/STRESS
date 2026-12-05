"""Zero-phase biomedical filtering and signal conditioning for Empatica E4 signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt


def _safe_sosfiltfilt(sos: np.ndarray, x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Apply zero-phase SOS filtering with safe handling for short edge signals."""
    n = x.shape[axis]
    padlen = min(3 * (2 * sos.shape[0] + 1), max(0, n - 1))
    if n <= 9:
        return x.astype(np.float32, copy=True)
    return sosfiltfilt(sos, x, axis=axis, padlen=padlen).astype(np.float32)


def bandpass_bvp(
    bvp: np.ndarray,
    fs: float = 64.0,
    low_hz: float = 0.5,
    high_hz: float = 8.0,
    order: int = 4,
) -> np.ndarray:
    """Bandpass filter wrist BVP/PPG signal (0.5-8.0 Hz covers 30-480 bpm + harmonics)."""
    bvp_clean = np.nan_to_num(np.asarray(bvp, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    nyq = 0.5 * fs
    low = max(1e-4, low_hz / nyq)
    high = min(0.99, high_hz / nyq)
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    return _safe_sosfiltfilt(sos, bvp_clean, axis=0)


def lowpass_eda(
    eda: np.ndarray,
    fs: float = 4.0,
    cutoff_hz: float = 1.0,
    order: int = 4,
) -> np.ndarray:
    """Low-pass filter EDA signal while preserving tonic levels and SCR peaks."""
    eda_arr = np.asarray(eda, dtype=np.float64).copy()
    if np.any(~np.isfinite(eda_arr)):
        valid = np.isfinite(eda_arr)
        if np.any(valid):
            idx = np.arange(len(eda_arr))
            eda_arr = np.interp(idx, idx[valid], eda_arr[valid])
        else:
            eda_arr = np.zeros_like(eda_arr)
    eda_arr = np.clip(eda_arr, 0.0, 150.0)
    nyq = 0.5 * fs
    wn = min(0.95, cutoff_hz / nyq)
    sos = butter(order, wn, btype="lowpass", output="sos")
    filtered = _safe_sosfiltfilt(sos, eda_arr, axis=0)
    return np.clip(filtered, 0.0, 150.0).astype(np.float32)


def clean_temp(
    temp: np.ndarray,
    fs: float = 4.0,
    cutoff_hz: float = 0.5,
    order: int = 2,
) -> np.ndarray:
    """Smooth wrist skin temperature while retaining slow autonomic thermal shifts."""
    t_arr = np.asarray(temp, dtype=np.float64).copy()
    if np.any(~np.isfinite(t_arr)):
        valid = np.isfinite(t_arr)
        if np.any(valid):
            idx = np.arange(len(t_arr))
            t_arr = np.interp(idx, idx[valid], t_arr[valid])
        else:
            t_arr = np.full_like(t_arr, 32.0)
    nyq = 0.5 * fs
    wn = min(0.95, cutoff_hz / nyq)
    sos = butter(order, wn, btype="lowpass", output="sos")
    return _safe_sosfiltfilt(sos, t_arr, axis=0)


def separate_acc_gravity(
    acc: np.ndarray,
    fs: float = 32.0,
    cutoff_hz: float = 0.3,
    order: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Separate triaxial acceleration (g) into gravity, dynamic motion, and ENMO.

    Returns:
        acc_gravity: (N, 3) low-pass posture/gravity vector in g
        acc_dynamic: (N, 3) high-pass bodily acceleration in g
        acc_enmo: (N,) Euclidean Norm Minus One: max(0, ||a||_2 - g_ref) in g
    """
    acc_arr = np.nan_to_num(np.asarray(acc, dtype=np.float64), nan=0.0)
    nyq = 0.5 * fs
    wn = min(0.95, cutoff_hz / nyq)
    sos_lp = butter(order, wn, btype="lowpass", output="sos")
    sos_hp = butter(order, wn, btype="highpass", output="sos")
    acc_gravity = _safe_sosfiltfilt(sos_lp, acc_arr, axis=0)
    acc_dynamic = _safe_sosfiltfilt(sos_hp, acc_arr, axis=0)

    raw_mag = np.linalg.norm(acc_arr, axis=1)
    grav_mag = np.linalg.norm(acc_gravity, axis=1)
    # Use local 1g reference calibrated gently around sensor scale
    g_ref = float(np.median(grav_mag))
    if not (0.7 <= g_ref <= 1.3):
        g_ref = 1.0
    acc_enmo = np.maximum(0.0, raw_mag - g_ref).astype(np.float32)
    return acc_gravity, acc_dynamic, acc_enmo


@dataclass
class FilteredSubjectSignals:
    """Preprocessed continuous signals for a single subject."""

    bvp_filt: np.ndarray
    eda_filt: np.ndarray
    temp_filt: np.ndarray
    acc_raw: np.ndarray
    acc_gravity: np.ndarray
    acc_dynamic: np.ndarray
    acc_enmo: np.ndarray


def preprocess_subject_signals(
    bvp: np.ndarray,
    acc: np.ndarray,
    eda: np.ndarray,
    temp: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> FilteredSubjectSignals:
    """Apply standardized signal conditioning to all 4 Empatica E4 modalities."""
    sig_cfg = (cfg or {}).get("signals", {})
    flt = sig_cfg.get("filtering", {})

    bvp_hz = float(sig_cfg.get("bvp_hz", 64))
    acc_hz = float(sig_cfg.get("acc_hz", 32))
    eda_hz = float(sig_cfg.get("eda_hz", 4))
    temp_hz = float(sig_cfg.get("temp_hz", 4))

    bvp_band = flt.get("bvp_bandpass_hz", [0.5, 8.0])
    bvp_f = bandpass_bvp(
        bvp,
        fs=bvp_hz,
        low_hz=float(bvp_band[0]),
        high_hz=float(bvp_band[1]),
        order=int(flt.get("bvp_order", 4)),
    )
    eda_f = lowpass_eda(
        eda,
        fs=eda_hz,
        cutoff_hz=float(flt.get("eda_lowpass_hz", 1.0)),
        order=int(flt.get("eda_order", 4)),
    )
    temp_f = clean_temp(
        temp,
        fs=temp_hz,
        cutoff_hz=float(flt.get("temp_lowpass_hz", 0.5)),
        order=2,
    )
    acc_g, acc_dyn, acc_enmo = separate_acc_gravity(
        acc,
        fs=acc_hz,
        cutoff_hz=float(flt.get("acc_dynamic_highpass_hz", 0.3)),
        order=int(flt.get("acc_order", 4)),
    )

    return FilteredSubjectSignals(
        bvp_filt=bvp_f,
        eda_filt=eda_f,
        temp_filt=temp_f,
        acc_raw=np.asarray(acc, dtype=np.float32),
        acc_gravity=acc_g,
        acc_dynamic=acc_dyn,
        acc_enmo=acc_enmo,
    )
