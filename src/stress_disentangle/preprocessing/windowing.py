"""60-second windowing with 5-second stride, label purity filtering, and multi-rate resampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from ..data.schema import (
    DALIA_ACTIVITY_NAMES,
    DALIA_EXERTION_INTENSITY,
    DALIA_EXERTION_LABELS,
    UNKNOWN_LABEL,
    WESAD_CONDITION_NAMES,
    WESAD_VALID_LABELS,
    SubjectRecord,
)
from .filtering import FilteredSubjectSignals


@dataclass
class RawWindowItem:
    """Single 60s window slice with aligned signals, metadata, and ground-truth labels."""

    dataset: str
    subject_id: str
    start_sec: float
    raw_label_code: int
    condition_name: str
    y_stress: int
    y_exertion: int
    y_intensity: float
    is_baseline_window: bool
    ecg_hr_bpm: float
    bvp_64hz: np.ndarray
    eda_4hz: np.ndarray
    temp_4hz: np.ndarray
    acc_raw_32hz: np.ndarray
    acc_dyn_32hz: np.ndarray
    acc_grav_32hz: np.ndarray
    acc_enmo_32hz: np.ndarray
    seq_32hz: np.ndarray  # (7, T_32) [BVP, EDA, TEMP, ACCx, ACCy, ACCz, ACC_dyn_mag]


def _resolve_window_labels(
    dataset: str,
    label_slice_4hz: np.ndarray,
    min_purity: float,
) -> tuple[bool, int, str, int, int, float, bool]:
    """Validate label purity and assign task targets without fabricating missing labels."""
    vals, counts = np.unique(label_slice_4hz, return_counts=True)
    best_idx = int(np.argmax(counts))
    dom_code = int(vals[best_idx])
    purity = float(counts[best_idx]) / float(len(label_slice_4hz))
    if purity < min_purity:
        return False, dom_code, "mixed_transition", UNKNOWN_LABEL, UNKNOWN_LABEL, float("nan"), False

    if dataset == "wesad":
        if dom_code not in WESAD_VALID_LABELS:
            return False, dom_code, WESAD_CONDITION_NAMES.get(dom_code, "other"), UNKNOWN_LABEL, UNKNOWN_LABEL, float("nan"), False
        cond = WESAD_CONDITION_NAMES[dom_code]
        y_stress = 1 if dom_code == 2 else 0
        # WESAD has no physical exercise protocol; non-stress seated phases are low intensity
        y_exertion = 0
        # Mask TSST regression intensity as NaN so psychological HR is not conflated with METs,
        # while resting baseline/amusement/meditation have stationary intensity ~0.04
        y_intensity = float("nan") if dom_code == 2 else 0.04
        is_baseline = dom_code == 1
        return True, dom_code, cond, y_stress, y_exertion, y_intensity, is_baseline

    if dataset == "ppg_dalia":
        if dom_code == 0 or dom_code not in DALIA_ACTIVITY_NAMES:
            return False, dom_code, "transient", UNKNOWN_LABEL, UNKNOWN_LABEL, float("nan"), False
        cond = DALIA_ACTIVITY_NAMES[dom_code]
        # PPG-DaLiA does NOT contain ground-truth psychological stress annotations
        y_stress = UNKNOWN_LABEL
        y_exertion = DALIA_EXERTION_LABELS.get(dom_code, UNKNOWN_LABEL)
        y_intensity = float(DALIA_EXERTION_INTENSITY.get(dom_code, float("nan")))
        is_baseline = dom_code == 1  # Sitting resting calibration activity
        return True, dom_code, cond, y_stress, y_exertion, y_intensity, is_baseline

    raise ValueError(f"Unsupported dataset: {dataset}")


def _make_sequence_tensor_32hz(
    bvp_64: np.ndarray,
    eda_4: np.ndarray,
    temp_4: np.ndarray,
    acc_dyn_32: np.ndarray,
    target_len: int,
) -> np.ndarray:
    """Build synchronized (7, T) 32 Hz window tensor: [BVP, EDA, TEMP, ACCx, ACCy, ACCz, ACC_mag]."""
    # Decimate BVP 64 -> 32 Hz with polyphase anti-aliasing filter
    bvp_32 = resample_poly(bvp_64.astype(np.float64), up=1, down=2)[:target_len]
    # Upsample 4 -> 32 Hz smoothly (zero-order / linear interpolation along uniform time grid)
    t_4 = np.arange(len(eda_4), dtype=np.float64) * 8.0
    t_32 = np.arange(target_len, dtype=np.float64)
    eda_32 = np.interp(t_32, t_4, eda_4.astype(np.float64))
    temp_32 = np.interp(t_32, t_4, temp_4.astype(np.float64))

    acc_x = acc_dyn_32[:target_len, 0]
    acc_y = acc_dyn_32[:target_len, 1]
    acc_z = acc_dyn_32[:target_len, 2]
    acc_mag = np.linalg.norm(acc_dyn_32[:target_len], axis=1)

    seq = np.vstack([bvp_32, eda_32, temp_32, acc_x, acc_y, acc_z, acc_mag]).astype(np.float32)
    return seq


def extract_subject_windows(
    rec: SubjectRecord,
    filt: FilteredSubjectSignals,
    cfg: dict[str, Any],
) -> list[RawWindowItem]:
    """Slice a continuous subject recording into 60s windows with 5s stride."""
    win_cfg = cfg["windowing"]
    win_sec = float(win_cfg.get("window_sec", 60.0))
    stride_sec = float(win_cfg.get("stride_sec", 5.0))
    min_purity = float(win_cfg.get("min_label_purity", 0.85))

    bvp_hz = int(rec.bvp_hz)
    acc_hz = int(rec.acc_hz)
    eda_hz = int(rec.eda_hz)
    temp_hz = int(rec.temp_hz)
    seq_len_32 = int(round(win_sec * 32))

    total_sec = rec.duration_sec
    windows: list[RawWindowItem] = []

    t = 0.0
    while t + win_sec <= total_sec + 1e-6:
        i_4_s = int(round(t * eda_hz))
        i_4_e = i_4_s + int(round(win_sec * eda_hz))
        lbl_slice = rec.label_4hz[i_4_s:i_4_e]
        if len(lbl_slice) < int(round(win_sec * eda_hz)):
            break

        valid, code, cond, y_stress, y_exertion, y_intensity, is_base = _resolve_window_labels(
            rec.dataset, lbl_slice, min_purity=min_purity
        )
        if not valid:
            t += stride_sec
            continue

        i_64_s = int(round(t * bvp_hz))
        i_64_e = i_64_s + int(round(win_sec * bvp_hz))
        i_32_s = int(round(t * acc_hz))
        i_32_e = i_32_s + int(round(win_sec * acc_hz))
        i_t_s = int(round(t * temp_hz))
        i_t_e = i_t_s + int(round(win_sec * temp_hz))

        bvp_w = filt.bvp_filt[i_64_s:i_64_e]
        eda_w = filt.eda_filt[i_4_s:i_4_e]
        temp_w = filt.temp_filt[i_t_s:i_t_e]
        acc_raw_w = filt.acc_raw[i_32_s:i_32_e]
        acc_dyn_w = filt.acc_dynamic[i_32_s:i_32_e]
        acc_grav_w = filt.acc_gravity[i_32_s:i_32_e]
        acc_enmo_w = filt.acc_enmo[i_32_s:i_32_e]

        if (
            len(bvp_w) < int(round(win_sec * bvp_hz))
            or len(acc_raw_w) < seq_len_32
            or len(eda_w) < int(round(win_sec * eda_hz))
            or len(temp_w) < int(round(win_sec * temp_hz))
        ):
            break

        # Ground-truth ECG HR aligned to [t, t + 60s] (PPG-DaLiA label is 8s window @ 2s shift)
        ecg_hr_val = float("nan")
        if rec.ecg_hr_2s is not None and len(rec.ecg_hr_2s) > 0:
            hr_s = max(0, int(round(t / 2.0)))
            hr_e = min(len(rec.ecg_hr_2s), int(round((t + win_sec - 8.0) / 2.0)) + 1)
            if hr_e > hr_s:
                hr_slice = rec.ecg_hr_2s[hr_s:hr_e]
                hr_slice = hr_slice[np.isfinite(hr_slice)]
                if len(hr_slice) > 0:
                    ecg_hr_val = float(np.mean(hr_slice))

        seq = _make_sequence_tensor_32hz(bvp_w, eda_w, temp_w, acc_dyn_w, target_len=seq_len_32)

        windows.append(
            RawWindowItem(
                dataset=rec.dataset,
                subject_id=rec.subject_id,
                start_sec=float(t),
                raw_label_code=code,
                condition_name=cond,
                y_stress=y_stress,
                y_exertion=y_exertion,
                y_intensity=y_intensity,
                is_baseline_window=is_base,
                ecg_hr_bpm=ecg_hr_val,
                bvp_64hz=bvp_w,
                eda_4hz=eda_w,
                temp_4hz=temp_w,
                acc_raw_32hz=acc_raw_w,
                acc_dyn_32hz=acc_dyn_w,
                acc_grav_32hz=acc_grav_w,
                acc_enmo_32hz=acc_enmo_w,
                seq_32hz=seq,
            )
        )
        t += stride_sec

    return windows
