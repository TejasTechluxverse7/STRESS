"""Unified feature extraction pipeline building WindowedDataset from SubjectRecords."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..data.schema import SubjectRecord, WindowedDataset
from ..preprocessing.filtering import preprocess_subject_signals
from ..preprocessing.quality import compute_window_sqi
from ..preprocessing.windowing import RawWindowItem, extract_subject_windows
from .bvp_hrv import extract_bvp_hrv_features
from .eda_features import extract_eda_features
from .temp_acc_features import extract_acc_features, extract_temp_features


# Canonical physiological vector predicted by the Activity-Conditioned Physiological Model
PHYSIOLOGICAL_TARGET_NAMES: list[str] = [
    "bvp_hr_mean",
    "bvp_rmssd_ms",
    "bvp_sdnn_ms",
    "bvp_log_lf_hf",
    "eda_log_tonic_mean",
    "eda_phasic_mean",
    "eda_scr_rate_per_min",
    "temp_mean",
    "temp_slope_c_per_min",
]


def extract_features_for_window(
    win: RawWindowItem,
    cfg: dict[str, Any],
) -> tuple[dict[str, float], dict[str, str], float]:
    """Compute all modality features and group mappings for one 60s window."""
    sig_cfg = cfg["signals"]
    bvp_hz = float(sig_cfg.get("bvp_hz", 64))
    acc_hz = float(sig_cfg.get("acc_hz", 32))
    eda_hz = float(sig_cfg.get("eda_hz", 4))
    temp_hz = float(sig_cfg.get("temp_hz", 4))

    f_bvp = extract_bvp_hrv_features(win.bvp_64hz, fs=bvp_hz)
    f_eda = extract_eda_features(win.eda_4hz, fs=eda_hz, cfg=cfg)
    f_temp = extract_temp_features(win.temp_4hz, fs=temp_hz)
    f_acc = extract_acc_features(
        win.acc_dyn_32hz, win.acc_grav_32hz, win.acc_enmo_32hz, fs=acc_hz
    )
    f_sqi = compute_window_sqi(
        win.bvp_64hz,
        win.eda_4hz,
        win.temp_4hz,
        win.acc_raw_32hz,
        bvp_hz=bvp_hz,
        eda_hz=eda_hz,
        temp_hz=temp_hz,
    )

    merged: dict[str, float] = {}
    groups: dict[str, str] = {}
    for k, v in f_bvp.items():
        merged[k] = v
        groups[k] = "bvp_hrv"
    for k, v in f_eda.items():
        merged[k] = v
        groups[k] = "eda"
    for k, v in f_temp.items():
        merged[k] = v
        groups[k] = "temp"
    for k, v in f_acc.items():
        merged[k] = v
        groups[k] = "activity"
    for k, v in f_sqi.items():
        merged[k] = v
        groups[k] = "quality"

    return merged, groups, float(f_sqi["sqi_composite"])


def extract_features_for_subject(
    rec: SubjectRecord,
    cfg: dict[str, Any],
) -> tuple[list[RawWindowItem], list[dict[str, float]], dict[str, str], list[float]]:
    """Filter, window, assess quality, and extract features for one SubjectRecord."""
    filt = preprocess_subject_signals(rec.bvp, rec.acc, rec.eda, rec.temp, cfg=cfg)
    windows = extract_subject_windows(rec, filt, cfg=cfg)
    min_sqi = float(cfg["windowing"].get("min_sqi_score", 0.35))

    kept_windows: list[RawWindowItem] = []
    kept_feats: list[dict[str, float]] = []
    kept_sqis: list[float] = []
    group_map: dict[str, str] = {}

    for win in windows:
        feats, grp, sqi = extract_features_for_window(win, cfg)
        if not group_map:
            group_map = grp
        if sqi >= min_sqi:
            kept_windows.append(win)
            kept_feats.append(feats)
            kept_sqis.append(sqi)

    return kept_windows, kept_feats, group_map, kept_sqis


def build_windowed_dataset(
    subjects: list[SubjectRecord],
    cfg: dict[str, Any],
) -> WindowedDataset:
    """Build a unified WindowedDataset across all loaded subjects."""
    all_windows: list[RawWindowItem] = []
    all_feats: list[dict[str, float]] = []
    all_sqis: list[float] = []
    group_map: dict[str, str] = {}

    for rec in subjects:
        wins, feats, grp, sqis = extract_features_for_subject(rec, cfg)
        if grp and not group_map:
            group_map = grp
        all_windows.extend(wins)
        all_feats.extend(feats)
        all_sqis.extend(sqis)

    if not all_windows:
        raise RuntimeError("No valid windows extracted after quality and purity filtering.")

    feature_names = list(all_feats[0].keys())
    feature_groups: dict[str, list[int]] = {}
    for idx, fname in enumerate(feature_names):
        g = group_map[fname]
        feature_groups.setdefault(g, []).append(idx)

    X_features = np.array(
        [[row[k] for k in feature_names] for row in all_feats], dtype=np.float32
    )
    X_seq = np.stack([w.seq_32hz for w in all_windows], axis=0).astype(np.float32)

    return WindowedDataset(
        X_features=X_features,
        feature_names=feature_names,
        feature_groups=feature_groups,
        X_seq=X_seq,
        channel_names=["bvp", "eda", "temp", "acc_x", "acc_y", "acc_z", "acc_dyn_mag"],
        sqi_scores=np.array(all_sqis, dtype=np.float32),
        dataset_ids=np.array([w.dataset for w in all_windows], dtype=object),
        subject_ids=np.array([w.subject_id for w in all_windows], dtype=object),
        condition_names=np.array([w.condition_name for w in all_windows], dtype=object),
        raw_label_codes=np.array([w.raw_label_code for w in all_windows], dtype=np.int32),
        y_stress=np.array([w.y_stress for w in all_windows], dtype=np.int32),
        y_exertion=np.array([w.y_exertion for w in all_windows], dtype=np.int32),
        y_intensity=np.array([w.y_intensity for w in all_windows], dtype=np.float32),
        is_baseline_window=np.array([w.is_baseline_window for w in all_windows], dtype=bool),
        window_start_sec=np.array([w.start_sec for w in all_windows], dtype=np.float32),
        ecg_hr_bpm=np.array([w.ecg_hr_bpm for w in all_windows], dtype=np.float32),
        is_real=np.ones(len(all_windows), dtype=bool),
    )
