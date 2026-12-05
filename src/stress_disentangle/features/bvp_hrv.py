"""BVP pulse peak detection, IBI artifact filtering, and time/frequency HRV extraction."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, lombscargle, welch


def _parabolic_peak_refine(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Refine discrete peak indices with quadratic interpolation for sub-sample precision."""
    refined = idx.astype(np.float64)
    for k, i in enumerate(idx):
        if 1 <= i < len(x) - 1:
            y0, y1, y2 = float(x[i - 1]), float(x[i]), float(x[i + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                delta = 0.5 * (y0 - y2) / denom
                if -0.5 <= delta <= 0.5:
                    refined[k] += delta
    return refined


def extract_bvp_hrv_features(bvp_win: np.ndarray, fs: float = 64.0) -> dict[str, float]:
    """Extract time-domain, frequency-domain (Lomb-Scargle), and morphology HRV features."""
    x = np.asarray(bvp_win, dtype=np.float64)
    n = len(x)

    # Spectral cardiac dominant frequency as motion-robust HR estimate
    nperseg = min(n, int(15 * fs))
    freqs_w, psd_w = welch(x, fs=fs, nperseg=nperseg)
    c_mask = (freqs_w >= 0.65) & (freqs_w <= 3.5)
    if np.any(c_mask) and np.max(psd_w[c_mask]) > 0:
        f_dom = float(freqs_w[c_mask][np.argmax(psd_w[c_mask])])
        spectral_hr = 60.0 * f_dom
    else:
        spectral_hr = 70.0

    # Robust amplitude normalization for peak detection
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) + 1e-6
    x_norm = (x - med) / (1.4826 * mad)

    min_dist = max(1, int(round(0.28 * fs)))  # >= 280 ms refractory (~214 bpm max)
    peaks, props = find_peaks(x_norm, distance=min_dist, prominence=0.35, height=0.0)

    if len(peaks) < 3:
        return {
            "bvp_hr_mean": spectral_hr,
            "bvp_hr_std": 0.0,
            "bvp_hr_min": spectral_hr,
            "bvp_hr_max": spectral_hr,
            "bvp_hr_range": 0.0,
            "bvp_ibi_mean_ms": 60000.0 / max(spectral_hr, 40.0),
            "bvp_sdnn_ms": 0.0,
            "bvp_rmssd_ms": 0.0,
            "bvp_sdsd_ms": 0.0,
            "bvp_pnn50": 0.0,
            "bvp_lf_power": 0.0,
            "bvp_hf_power": 0.0,
            "bvp_lf_hf_ratio": 1.0,
            "bvp_log_lf_hf": 0.0,
            "bvp_lf_nu": 0.5,
            "bvp_hf_nu": 0.5,
            "bvp_amp_mean": float(np.std(x)),
            "bvp_amp_std": 0.0,
            "bvp_valid_ibi_frac": 0.0,
            "bvp_spectral_hr_bpm": spectral_hr,
        }

    t_peaks = _parabolic_peak_refine(x_norm, peaks) / fs
    raw_ibi_ms = np.diff(t_peaks) * 1000.0
    t_mid = 0.5 * (t_peaks[:-1] + t_peaks[1:])

    # Physiological range + Malik quotient artifact filter against 5-beat rolling median
    in_phys = (raw_ibi_ms >= 280.0) & (raw_ibi_ms <= 1500.0)
    valid_mask = in_phys.copy()
    for i in range(len(raw_ibi_ms)):
        if not in_phys[i]:
            continue
        lo = max(0, i - 2)
        hi = min(len(raw_ibi_ms), i + 3)
        nbrs = raw_ibi_ms[lo:hi][in_phys[lo:hi]]
        if len(nbrs) >= 2:
            loc_med = float(np.median(nbrs))
            if abs(raw_ibi_ms[i] - loc_med) > 0.25 * loc_med:
                valid_mask[i] = False

    valid_frac = float(np.mean(valid_mask)) if len(raw_ibi_ms) > 0 else 0.0
    valid_ibi = raw_ibi_ms[valid_mask]
    valid_t = t_mid[valid_mask]
    valid_idx = np.where(valid_mask)[0]

    if len(valid_ibi) < 3:
        valid_ibi = raw_ibi_ms[in_phys]
        valid_t = t_mid[in_phys]
        valid_idx = np.where(in_phys)[0]

    if len(valid_ibi) < 2:
        hr_fallback = spectral_hr
        return {
            "bvp_hr_mean": hr_fallback,
            "bvp_hr_std": 0.0,
            "bvp_hr_min": hr_fallback,
            "bvp_hr_max": hr_fallback,
            "bvp_hr_range": 0.0,
            "bvp_ibi_mean_ms": 60000.0 / max(hr_fallback, 40.0),
            "bvp_sdnn_ms": 0.0,
            "bvp_rmssd_ms": 0.0,
            "bvp_sdsd_ms": 0.0,
            "bvp_pnn50": 0.0,
            "bvp_lf_power": 0.0,
            "bvp_hf_power": 0.0,
            "bvp_lf_hf_ratio": 1.0,
            "bvp_log_lf_hf": 0.0,
            "bvp_lf_nu": 0.5,
            "bvp_hf_nu": 0.5,
            "bvp_amp_mean": float(np.std(x)),
            "bvp_amp_std": 0.0,
            "bvp_valid_ibi_frac": valid_frac,
            "bvp_spectral_hr_bpm": spectral_hr,
        }

    inst_hr = 60000.0 / valid_ibi
    hr_mean = float(np.mean(inst_hr))
    hr_std = float(np.std(inst_hr, ddof=1)) if len(inst_hr) > 1 else 0.0
    hr_min = float(np.min(inst_hr))
    hr_max = float(np.max(inst_hr))
    ibi_mean = float(np.mean(valid_ibi))
    sdnn = float(np.std(valid_ibi, ddof=1)) if len(valid_ibi) > 1 else 0.0

    # Only compute successive differences across truly adjacent valid beats
    adj_mask = np.diff(valid_idx) == 1
    if np.any(adj_mask):
        succ_diffs = np.diff(valid_ibi)[adj_mask]
        rmssd = float(np.sqrt(np.mean(succ_diffs ** 2)))
        sdsd = float(np.std(succ_diffs, ddof=1)) if len(succ_diffs) > 1 else 0.0
        pnn50 = float(np.mean(np.abs(succ_diffs) > 50.0))
    else:
        succ_diffs = np.diff(valid_ibi)
        rmssd = float(np.sqrt(np.mean(succ_diffs ** 2))) if len(succ_diffs) > 0 else 0.0
        sdsd = float(np.std(succ_diffs, ddof=1)) if len(succ_diffs) > 1 else 0.0
        pnn50 = float(np.mean(np.abs(succ_diffs) > 50.0)) if len(succ_diffs) > 0 else 0.0

    # Lomb-Scargle frequency-domain HRV (handles uneven valid IBIs cleanly)
    lf_power, hf_power = 0.0, 0.0
    if len(valid_ibi) >= 6 and (valid_t[-1] - valid_t[0]) >= 15.0:
        y_detrend = valid_ibi - np.mean(valid_ibi)
        if np.std(y_detrend) > 1e-6:
            freqs_hrv = np.linspace(0.04, 0.40, 128)
            ang_freqs = 2.0 * np.pi * freqs_hrv
            pgram = lombscargle(valid_t, y_detrend, ang_freqs, precenter=True, normalize=False)
            lf_m = (freqs_hrv >= 0.04) & (freqs_hrv < 0.15)
            hf_m = (freqs_hrv >= 0.15) & (freqs_hrv <= 0.40)
            lf_power = float(np.trapezoid(pgram[lf_m], freqs_hrv[lf_m]))
            hf_power = float(np.trapezoid(pgram[hf_m], freqs_hrv[hf_m]))

    tot_lf_hf = lf_power + hf_power
    lf_hf_ratio = float(lf_power / (hf_power + 1e-6)) if tot_lf_hf > 0 else 1.0
    log_lf_hf = float(np.log1p(lf_power) - np.log1p(hf_power))
    lf_nu = float(lf_power / (tot_lf_hf + 1e-9)) if tot_lf_hf > 0 else 0.5
    hf_nu = float(hf_power / (tot_lf_hf + 1e-9)) if tot_lf_hf > 0 else 0.5

    prom = np.asarray(props.get("prominences", np.array([np.std(x)])), dtype=np.float64)
    scale_amp = 1.4826 * mad
    amp_vals = prom * scale_amp

    return {
        "bvp_hr_mean": hr_mean,
        "bvp_hr_std": hr_std,
        "bvp_hr_min": hr_min,
        "bvp_hr_max": hr_max,
        "bvp_hr_range": hr_max - hr_min,
        "bvp_ibi_mean_ms": ibi_mean,
        "bvp_sdnn_ms": sdnn,
        "bvp_rmssd_ms": rmssd,
        "bvp_sdsd_ms": sdsd,
        "bvp_pnn50": pnn50,
        "bvp_lf_power": lf_power,
        "bvp_hf_power": hf_power,
        "bvp_lf_hf_ratio": min(lf_hf_ratio, 50.0),
        "bvp_log_lf_hf": log_lf_hf,
        "bvp_lf_nu": lf_nu,
        "bvp_hf_nu": hf_nu,
        "bvp_amp_mean": float(np.mean(amp_vals)),
        "bvp_amp_std": float(np.std(amp_vals)) if len(amp_vals) > 1 else 0.0,
        "bvp_valid_ibi_frac": valid_frac,
        "bvp_spectral_hr_bpm": spectral_hr,
    }
