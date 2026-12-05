"""Convex tonic/phasic EDA decomposition (cvxEDA-style FISTA) and SCR feature extraction."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.signal import find_peaks


@lru_cache(maxsize=16)
def _build_cvxeda_operators(
    n: int,
    fs: float,
    tau_rise: float,
    tau_decay: float,
    smooth_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Precompute Bateman dictionary H, SPD projection P = I - A^-1, and Lipschitz bound."""
    # Bateman impulse response h(t) = exp(-t/tau_decay) - exp(-t/tau_rise), peak-normalized
    t = np.arange(n, dtype=np.float64) / fs
    h = np.exp(-t / tau_decay) - np.exp(-t / tau_rise)
    h[0] = 0.0
    max_h = float(np.max(h))
    if max_h > 1e-12:
        h /= max_h

    # Toeplitz convolution matrix H (N x N)
    H = np.zeros((n, n), dtype=np.float64)
    for j in range(n):
        H[j:, j] = h[: n - j]

    # Second-order difference operator D2 ((N-2) x N) for natural cubic tonic spline
    D2 = np.zeros((max(1, n - 2), n), dtype=np.float64)
    if n >= 3:
        idx = np.arange(n - 2)
        D2[idx, idx] = 1.0
        D2[idx, idx + 1] = -2.0
        D2[idx, idx + 2] = 1.0

    A = np.eye(n, dtype=np.float64) + smooth_lambda * (D2.T @ D2)
    c_fac = cho_factor(A, lower=True)
    A_inv = cho_solve(c_fac, np.eye(n, dtype=np.float64))
    P = np.eye(n, dtype=np.float64) - A_inv
    # Symmetrize numerically
    P = 0.5 * (P + P.T)

    M = H.T @ P @ H
    M = 0.5 * (M + M.T)
    # Spectral norm (Lipschitz constant of gradient M u - H^T P y)
    lipschitz = float(np.linalg.eigvalsh(M)[-1]) + 1e-8
    return H, A_inv, P, M, lipschitz


def decompose_eda_convex(
    eda_win: np.ndarray,
    fs: float = 4.0,
    tau_rise_sec: float = 0.75,
    tau_decay_sec: float = 4.0,
    l1_lambda: float = 0.15,
    smooth_lambda: float = 50.0,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose EDA y = tonic + phasic + residual via exact convex FISTA.

    Solves:
        min_{t, u >= 0} 0.5 ||y - t - H u||_2^2 + 0.5 * smooth_lambda ||D2 t||_2^2 + l1_lambda ||u||_1
    by analytically eliminating t*(u) = (I + smooth_lambda D2^T D2)^{-1} (y - H u)
    and running accelerated proximal gradient (FISTA) on u >= 0.

    Returns:
        tonic: smooth Skin Conductance Level (SCL)
        phasic: H @ u (non-negative Skin Conductance Response signal)
        smna_u: sparse non-negative sudomotor nerve activity impulses
    """
    y = np.asarray(eda_win, dtype=np.float64).reshape(-1)
    n = len(y)
    if n < 8 or np.std(y) < 1e-8:
        return y.copy(), np.zeros_like(y), np.zeros_like(y)

    H, A_inv, P, M, lipschitz = _build_cvxeda_operators(
        n=n,
        fs=float(fs),
        tau_rise=float(tau_rise_sec),
        tau_decay=float(tau_decay_sec),
        smooth_lambda=float(smooth_lambda),
    )

    # Scale regularization softly if raw conductance magnitude is very small
    scale = max(float(np.std(y)), 0.05)
    lam = float(l1_lambda) * scale

    b = H.T @ (P @ y)
    step = 1.0 / lipschitz

    u = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    t_fista = 1.0

    for _ in range(max_iter):
        grad = M @ z - b
        u_next = np.maximum(0.0, z - step * (grad + lam))
        if np.max(np.abs(u_next - u)) < 1e-6:
            u = u_next
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
        z = u_next + ((t_fista - 1.0) / t_next) * (u_next - u)
        u = u_next
        t_fista = t_next

    phasic = H @ u
    tonic = A_inv @ (y - phasic)
    return tonic, phasic, u


def extract_eda_features(
    eda_win: np.ndarray,
    fs: float = 4.0,
    cfg: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract tonic, phasic, SMNA, and SCR peak features from 60s EDA window."""
    eda_cfg = (cfg or {}).get("eda_decomposition", {})
    tau_rise = float(eda_cfg.get("tau_rise_sec", 0.75))
    tau_decay = float(eda_cfg.get("tau_decay_sec", 4.0))
    l1_lam = float(eda_cfg.get("l1_lambda", 0.15))
    smooth_lam = float(eda_cfg.get("smooth_lambda", 50.0))
    max_iter = int(eda_cfg.get("max_iter", 200))
    scr_prom = float(eda_cfg.get("scr_min_prominence", 0.02))

    y = np.asarray(eda_win, dtype=np.float64)
    tonic, phasic, smna = decompose_eda_convex(
        y,
        fs=fs,
        tau_rise_sec=tau_rise,
        tau_decay_sec=tau_decay,
        l1_lambda=l1_lam,
        smooth_lambda=smooth_lam,
        max_iter=max_iter,
    )

    t_sec = np.arange(len(y), dtype=np.float64) / fs
    t_min = t_sec / 60.0
    if len(t_min) >= 2:
        tonic_slope = float(np.polyfit(t_min, tonic, 1)[0])
    else:
        tonic_slope = 0.0

    # SCR peak detection on phasic component
    adaptive_prom = max(scr_prom, 0.01 * float(np.mean(np.maximum(tonic, 0.1))))
    peaks, props = find_peaks(
        phasic,
        distance=max(1, int(round(1.5 * fs))),
        prominence=adaptive_prom,
    )
    win_min = max(len(y) / fs / 60.0, 1e-3)
    scr_count = int(len(peaks))
    scr_amps = np.asarray(props.get("prominences", np.array([])), dtype=np.float64)

    return {
        "eda_raw_mean": float(np.mean(y)),
        "eda_raw_std": float(np.std(y)),
        "eda_log_mean": float(np.log1p(max(float(np.mean(y)), 0.0))),
        "eda_tonic_mean": float(np.mean(tonic)),
        "eda_tonic_std": float(np.std(tonic)),
        "eda_tonic_slope": tonic_slope,
        "eda_log_tonic_mean": float(np.log1p(max(float(np.mean(tonic)), 0.0))),
        "eda_phasic_mean": float(np.mean(phasic)),
        "eda_phasic_std": float(np.std(phasic)),
        "eda_phasic_max": float(np.max(phasic)),
        "eda_phasic_auc": float(np.trapezoid(np.maximum(phasic, 0.0), t_sec)),
        "eda_log_phasic_mean": float(np.log1p(max(float(np.mean(phasic)), 0.0))),
        "eda_smna_sum": float(np.sum(smna)),
        "eda_smna_max": float(np.max(smna)),
        "eda_scr_count": float(scr_count),
        "eda_scr_rate_per_min": float(scr_count / win_min),
        "eda_scr_amp_mean": float(np.mean(scr_amps)) if len(scr_amps) > 0 else 0.0,
        "eda_scr_amp_max": float(np.max(scr_amps)) if len(scr_amps) > 0 else 0.0,
        "eda_scr_amp_sum": float(np.sum(scr_amps)) if len(scr_amps) > 0 else 0.0,
    }
