"""Canonical data schemas and domain-agnostic label definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


UNKNOWN_LABEL: int = -1

# WESAD protocol labels (700 Hz native, resampled to 4 Hz alignment grid)
WESAD_CONDITION_NAMES: dict[int, str] = {
    0: "transient",
    1: "baseline",
    2: "stress",
    3: "amusement",
    4: "meditation",
    5: "ignore_5",
    6: "ignore_6",
    7: "ignore_7",
}

# Valid evaluated WESAD protocol classes
WESAD_VALID_LABELS: set[int] = {1, 2, 3, 4}

# PPG-DaLiA activity codes (4 Hz native)
DALIA_ACTIVITY_NAMES: dict[int, str] = {
    0: "transient",
    1: "sitting",
    2: "stairs",
    3: "table_soccer",
    4: "cycling",
    5: "driving",
    6: "lunch_break",
    7: "walking",
    8: "working",
}

# Binary physical exertion mapping for PPG-DaLiA:
# Clearly vigorous/moderate locomotion or aerobic exertion (stairs, cycling, walking) = 1
# Clearly sedentary/low-exertion (sitting, lunch_break, working, driving) = 0
# Table soccer (3) is intermittent light/moderate play -> marked UNKNOWN (-1) for binary exertion
# classification so binary exertion boundary stays clean, while keeping continuous intensity!
DALIA_EXERTION_LABELS: dict[int, int] = {
    0: UNKNOWN_LABEL,
    1: 0,             # sitting
    2: 1,             # stairs
    3: UNKNOWN_LABEL, # table soccer (intermittent)
    4: 1,             # cycling
    5: 0,             # driving (sedentary posture, cognitive load)
    6: 0,             # lunch_break (seated/light)
    7: 1,             # walking
    8: 0,             # working (seated desk)
}

# Compendium of Physical Activities (Ainsworth et al., 2011) normalized exertion intensity in [0, 1]
# Mapped conservatively from METs via (MET - 1.0) / 7.0 clipped to [0, 1]
DALIA_EXERTION_INTENSITY: dict[int, float] = {
    1: 0.04,  # Sitting (~1.3 MET)
    2: 0.85,  # Stairs (~7.0 MET)
    3: 0.35,  # Table soccer (~3.5 MET)
    4: 0.90,  # Cycling (~7.3 MET)
    5: 0.12,  # Driving (~1.8 MET)
    6: 0.10,  # Lunch break (~1.7 MET)
    7: 0.50,  # Walking (~4.5 MET)
    8: 0.07,  # Working (~1.5 MET)
}


@dataclass
class SubjectRecord:
    """Synchronized Empatica E4 wrist wearable signals for one subject."""

    dataset: str
    subject_id: str
    bvp: np.ndarray          # (N_64,) float32 @ 64 Hz
    acc: np.ndarray          # (N_32, 3) float32 @ 32 Hz (in g units after standardization)
    eda: np.ndarray          # (N_4,) float32 @ 4 Hz (microSiemens)
    temp: np.ndarray         # (N_4,) float32 @ 4 Hz (deg Celsius)
    label_4hz: np.ndarray    # (N_4,) int16 protocol/activity code @ 4 Hz
    duration_sec: float
    bvp_hz: int = 64
    acc_hz: int = 32
    eda_hz: int = 4
    temp_hz: int = 4
    acc_unit_scale: float = 64.0  # Empatica E4 raw 1/64 g -> g
    ecg_hr_2s: np.ndarray | None = None  # PPG-DaLiA ground-truth ECG HR (8s win, 2s shift) if available
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class WindowedDataset:
    """Unified multi-dataset collection of 60s windows, features, signals, and labels."""

    X_features: np.ndarray        # (N, F) float32 engineered features (raw/unscaled at extraction)
    feature_names: list[str]
    feature_groups: dict[str, list[int]]  # e.g. 'activity', 'bvp_hrv', 'eda', 'temp', 'quality'
    X_seq: np.ndarray             # (N, C, T) float32 synchronized multi-channel time-series @ 32 Hz
    channel_names: list[str]
    sqi_scores: np.ndarray        # (N,) float32 composite window quality [0, 1]
    dataset_ids: np.ndarray       # (N,) object ('wesad' | 'ppg_dalia')
    subject_ids: np.ndarray       # (N,) object globally unique subject IDs
    condition_names: np.ndarray   # (N,) object human-readable protocol/activity name
    raw_label_codes: np.ndarray   # (N,) int32 original protocol/activity integer code
    y_stress: np.ndarray          # (N,) int32 {0, 1, -1} (-1 = unlabeled / masked)
    y_exertion: np.ndarray        # (N,) int32 {0, 1, -1} (-1 = unlabeled / intermittent)
    y_intensity: np.ndarray       # (N,) float32 [0, 1] or NaN where unknown
    is_baseline_window: np.ndarray  # (N,) bool True only for designated resting baseline windows
    window_start_sec: np.ndarray  # (N,) float32 start timestamp in seconds
    ecg_hr_bpm: np.ndarray        # (N,) float32 ground-truth ECG HR if available else NaN
    is_real: np.ndarray           # (N,) bool ALWAYS True for real dataset windows; False for counterfactuals

    def subset(self, mask: np.ndarray) -> "WindowedDataset":
        """Return a filtered copy preserving alignment across all fields."""
        return WindowedDataset(
            X_features=self.X_features[mask],
            feature_names=list(self.feature_names),
            feature_groups={k: list(v) for k, v in self.feature_groups.items()},
            X_seq=self.X_seq[mask],
            channel_names=list(self.channel_names),
            sqi_scores=self.sqi_scores[mask],
            dataset_ids=self.dataset_ids[mask],
            subject_ids=self.subject_ids[mask],
            condition_names=self.condition_names[mask],
            raw_label_codes=self.raw_label_codes[mask],
            y_stress=self.y_stress[mask],
            y_exertion=self.y_exertion[mask],
            y_intensity=self.y_intensity[mask],
            is_baseline_window=self.is_baseline_window[mask],
            window_start_sec=self.window_start_sec[mask],
            ecg_hr_bpm=self.ecg_hr_bpm[mask],
            is_real=self.is_real[mask],
        )
