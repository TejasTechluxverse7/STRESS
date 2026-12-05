"""Standardized activity-adjusted physiological residual computations."""

from __future__ import annotations

import numpy as np


def compute_physiological_residuals(
    y_phys_obs: np.ndarray,
    mu_phys_pred: np.ndarray,
    var_phys_pred: np.ndarray,
    target_names: list[str] | None = None,
    eps: float = 1e-4,
    clip_val: float = 8.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Compute standardized activity-conditioned physiological residuals:

        r = (y_phys_obs - mu_phys_pred) / sqrt(var_phys_pred + eps)

    Positive r_HR / r_EDA / r_SCR and negative r_RMSSD / r_TEMP indicate autonomic
    arousal exceeding what physical activity explains.
    """
    std = np.sqrt(np.maximum(var_phys_pred, 0.0) + eps)
    resid = (y_phys_obs - mu_phys_pred) / std
    resid = np.clip(resid, -clip_val, clip_val).astype(np.float32)

    l2_excess = np.sqrt(np.mean(resid ** 2, axis=1)).astype(np.float32)

    summary: dict[str, np.ndarray] = {"residual_l2_excess": l2_excess}
    if target_names is not None:
        # Signed autonomic arousal composite (+HR, -RMSSD, +EDA_phasic, +SCR, -TEMP_slope)
        signs = np.zeros(len(target_names), dtype=np.float32)
        for i, name in enumerate(target_names):
            if name in ("bvp_hr_mean", "bvp_log_lf_hf", "eda_log_tonic_mean", "eda_phasic_mean", "eda_scr_rate_per_min"):
                signs[i] = 1.0
            elif name in ("bvp_rmssd_ms", "bvp_sdnn_ms", "temp_mean", "temp_slope_c_per_min"):
                signs[i] = -1.0
        denom = max(float(np.sum(np.abs(signs))), 1.0)
        summary["residual_autonomic_index"] = (resid @ signs / denom).astype(np.float32)

    return resid, summary
