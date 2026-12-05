"""Skin temperature trend and triaxial accelerometer kinematic/postural feature extraction."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def extract_temp_features(temp_win: np.ndarray, fs: float = 4.0) -> dict[str, float]:
    """Extract wrist skin temperature level, linear slope, and half-window shift."""
    x = np.asarray(temp_win, dtype=np.float64)
    n = len(x)
    t_min = np.arange(n, dtype=np.float64) / (fs * 60.0)
    slope = float(np.polyfit(t_min, x, 1)[0]) if n >= 2 else 0.0

    quarter = max(1, n // 4)
    half_delta = float(np.mean(x[-quarter:]) - np.mean(x[:quarter]))
    deriv = np.diff(x) * fs
    deriv_rms = float(np.sqrt(np.mean(deriv ** 2))) if len(deriv) > 0 else 0.0

    return {
        "temp_mean": float(np.mean(x)),
        "temp_std": float(np.std(x)),
        "temp_min": float(np.min(x)),
        "temp_max": float(np.max(x)),
        "temp_range": float(np.max(x) - np.min(x)),
        "temp_slope_c_per_min": slope,
        "temp_half_delta": half_delta,
        "temp_deriv_rms": deriv_rms,
    }


def extract_acc_features(
    acc_dyn_win: np.ndarray,
    acc_grav_win: np.ndarray,
    acc_enmo_win: np.ndarray,
    fs: float = 32.0,
) -> dict[str, float]:
    """Extract biomechanical dynamic intensity, jerk, cadence, and postural tilt features."""
    dyn = np.asarray(acc_dyn_win, dtype=np.float64)
    grav = np.asarray(acc_grav_win, dtype=np.float64)
    enmo = np.asarray(acc_enmo_win, dtype=np.float64)

    dyn_mag = np.linalg.norm(dyn, axis=1)
    sma = float(np.mean(np.sum(np.abs(dyn), axis=1)))

    jerk = np.diff(dyn, axis=0) * fs
    jerk_mag = np.linalg.norm(jerk, axis=1) if len(jerk) > 0 else np.array([0.0])

    # Locomotion cadence & spectral entropy via triaxial summed PSD (preserves signed cadence without |.| doubling)
    nperseg = min(len(dyn), int(8 * fs))
    freqs, psd_xyz = welch(dyn - np.mean(dyn, axis=0), fs=fs, nperseg=nperseg, axis=0)
    psd = np.sum(psd_xyz, axis=1)
    psd_sum = float(np.sum(psd)) + 1e-12
    step_mask = (freqs >= 0.8) & (freqs <= 3.5)
    step_ratio = float(np.sum(psd[step_mask]) / psd_sum) if np.any(step_mask) else 0.0

    act_mask = (freqs >= 0.3) & (freqs <= 12.0)
    if np.any(act_mask) and np.max(psd[act_mask]) > 0:
        dom_freq = float(freqs[act_mask][np.argmax(psd[act_mask])])
    else:
        dom_freq = 0.0

    p_norm = psd / psd_sum
    p_norm = p_norm[p_norm > 1e-12]
    spec_entropy = float(-np.sum(p_norm * np.log2(p_norm))) if len(p_norm) > 0 else 0.0

    # Postural orientation angles from gravity vector (rad)
    g_norm = np.linalg.norm(grav, axis=1, keepdims=True) + 1e-8
    g_unit = grav / g_norm
    pitch = np.arcsin(np.clip(g_unit[:, 0], -1.0, 1.0))
    roll = np.arctan2(g_unit[:, 1], g_unit[:, 2])
    tilt_std = float(np.mean(np.std(g_unit, axis=0)))

    return {
        "acc_enmo_mean": float(np.mean(enmo)),
        "acc_enmo_std": float(np.std(enmo)),
        "acc_enmo_p95": float(np.percentile(enmo, 95)),
        "acc_enmo_max": float(np.max(enmo)),
        "acc_dyn_rms": float(np.sqrt(np.mean(dyn_mag ** 2))),
        "acc_dyn_mean": float(np.mean(dyn_mag)),
        "acc_dyn_std": float(np.std(dyn_mag)),
        "acc_dyn_iqr": float(np.percentile(dyn_mag, 75) - np.percentile(dyn_mag, 25)),
        "acc_dyn_p95": float(np.percentile(dyn_mag, 95)),
        "acc_sma": sma,
        "acc_jerk_mean": float(np.mean(jerk_mag)),
        "acc_jerk_max": float(np.max(jerk_mag)),
        "acc_dom_freq_hz": dom_freq,
        "acc_step_band_ratio": step_ratio,
        "acc_spec_entropy": spec_entropy,
        "acc_posture_pitch_mean": float(np.mean(pitch)),
        "acc_posture_roll_mean": float(np.mean(roll)),
        "acc_posture_tilt_std": tilt_std,
    }
