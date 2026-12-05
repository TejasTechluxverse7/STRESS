"""Leakage-free subject baseline calibration and training-fold population standardization."""

from __future__ import annotations

import numpy as np


class LeakageSafeNormalizer:
    """Two-stage normalizer preventing subject, test-label, and future-window leakage.

    Stage 1 (Subject Baseline Calibration, optional):
        For physiological autonomic features (HR/HRV, EDA, TEMP), subtracts each
        subject's resting baseline mean computed EXCLUSIVELY over windows flagged
        `is_baseline_window == True`. Physical kinematic ACC features and SQI scores
        are left uncentered in physical SI units so stationary rest stays comparable.
        If a subject lacks baseline windows (edge case), falls back to training-fold
        baseline mean without touching test non-baseline windows.

    Stage 2 (Population Standardization):
        Fits mean and std ONLY on `train_idx` and transforms train/val/test folds.
    """

    def __init__(
        self,
        mode: str = "baseline_calibrated",
        calibrate_groups: tuple[str, ...] = ("bvp_hrv", "eda", "temp"),
        clip_zscore: float = 8.0,
        baseline_min_windows: int = 3,
    ) -> None:
        if mode not in ("baseline_calibrated", "population_only"):
            raise ValueError(f"Unknown normalization mode: {mode}")
        self.mode = mode
        self.calibrate_groups = calibrate_groups
        self.clip_zscore = clip_zscore
        self.baseline_min_windows = baseline_min_windows

        self.cal_indices_: np.ndarray = np.array([], dtype=np.int64)
        self.pop_mean_: np.ndarray | None = None
        self.pop_std_: np.ndarray | None = None
        self.train_base_fallback_: np.ndarray | None = None
        self.seq_mean_: np.ndarray | None = None
        self.seq_std_: np.ndarray | None = None
        self._fit_train_subjects: set[str] = set()

    def _compute_subject_baseline_means(
        self,
        X: np.ndarray,
        subject_ids: np.ndarray,
        is_baseline_window: np.ndarray,
        fallback_mean: np.ndarray,
    ) -> dict[str, np.ndarray]:
        means: dict[str, np.ndarray] = {}
        for sid in np.unique(subject_ids):
            mask_base = (subject_ids == sid) & is_baseline_window
            if int(np.sum(mask_base)) >= self.baseline_min_windows:
                means[str(sid)] = np.nanmean(X[mask_base][:, self.cal_indices_], axis=0)
            elif int(np.sum(mask_base)) > 0:
                means[str(sid)] = np.nanmean(X[mask_base][:, self.cal_indices_], axis=0)
            else:
                means[str(sid)] = fallback_mean.copy()
        return means

    def _apply_subject_baseline(
        self,
        X: np.ndarray,
        subject_ids: np.ndarray,
        is_baseline_window: np.ndarray,
        fallback_mean: np.ndarray,
    ) -> np.ndarray:
        out = X.astype(np.float32, copy=True)
        if self.mode != "baseline_calibrated" or len(self.cal_indices_) == 0:
            return out
        subj_means = self._compute_subject_baseline_means(
            out, subject_ids, is_baseline_window, fallback_mean
        )
        for sid, mu in subj_means.items():
            idx = subject_ids == sid
            out[np.ix_(idx, self.cal_indices_)] -= mu.astype(np.float32)
        return out

    def fit(
        self,
        X: np.ndarray,
        feature_groups: dict[str, list[int]],
        subject_ids: np.ndarray,
        is_baseline_window: np.ndarray,
        train_mask: np.ndarray,
        X_seq: np.ndarray | None = None,
    ) -> "LeakageSafeNormalizer":
        """Fit baseline fallback and population statistics STRICTLY on `train_mask`."""
        train_idx = np.asarray(train_mask, dtype=bool)
        if not np.any(train_idx):
            raise ValueError("train_mask contains no samples.")

        cal_idx: list[int] = []
        for grp in self.calibrate_groups:
            cal_idx.extend(feature_groups.get(grp, []))
        self.cal_indices_ = np.array(sorted(set(cal_idx)), dtype=np.int64)
        self._fit_train_subjects = set(str(s) for s in np.unique(subject_ids[train_idx]))

        # Compute global baseline fallback exclusively from training subjects' baseline windows
        train_base = train_idx & is_baseline_window
        if len(self.cal_indices_) > 0:
            if np.any(train_base):
                self.train_base_fallback_ = np.nanmean(
                    X[train_base][:, self.cal_indices_], axis=0
                ).astype(np.float32)
            else:
                self.train_base_fallback_ = np.nanmean(
                    X[train_idx][:, self.cal_indices_], axis=0
                ).astype(np.float32)
        else:
            self.train_base_fallback_ = np.array([], dtype=np.float32)

        X_tr_cal = self._apply_subject_baseline(
            X[train_idx],
            subject_ids[train_idx],
            is_baseline_window[train_idx],
            self.train_base_fallback_,
        )
        X_tr_cal = np.nan_to_num(X_tr_cal, nan=0.0, posinf=0.0, neginf=0.0)
        self.pop_mean_ = np.mean(X_tr_cal, axis=0).astype(np.float32)
        std = np.std(X_tr_cal, axis=0).astype(np.float32)
        self.pop_std_ = np.maximum(std, 1e-5).astype(np.float32)

        if X_seq is not None:
            seq_tr = X_seq[train_idx]
            # (1, C, 1) channel-wise statistics across training subjects only
            self.seq_mean_ = np.mean(seq_tr, axis=(0, 2), keepdims=True).astype(np.float32)
            seq_std = np.std(seq_tr, axis=(0, 2), keepdims=True).astype(np.float32)
            self.seq_std_ = np.maximum(seq_std, 1e-5).astype(np.float32)

        return self

    def transform(
        self,
        X: np.ndarray,
        subject_ids: np.ndarray,
        is_baseline_window: np.ndarray,
    ) -> np.ndarray:
        """Transform split windows using ONLY each subject's resting baseline + train scaler."""
        if self.pop_mean_ is None or self.pop_std_ is None or self.train_base_fallback_ is None:
            raise RuntimeError("LeakageSafeNormalizer must be fitted before calling transform.")

        X_cal = self._apply_subject_baseline(
            X, subject_ids, is_baseline_window, self.train_base_fallback_
        )
        X_cal = np.nan_to_num(X_cal, nan=0.0, posinf=0.0, neginf=0.0)
        Z = (X_cal - self.pop_mean_) / self.pop_std_
        if self.clip_zscore is not None and self.clip_zscore > 0:
            Z = np.clip(Z, -self.clip_zscore, self.clip_zscore)
        return Z.astype(np.float32)

    def transform_seq(
        self,
        X_seq: np.ndarray,
        subject_ids: np.ndarray,
        is_baseline_window: np.ndarray,
    ) -> np.ndarray:
        """Normalize sequence tensor (N, C, T) without leaking test non-baseline frames."""
        if self.seq_mean_ is None or self.seq_std_ is None:
            raise RuntimeError("Normalizer was fitted without X_seq.")
        out = X_seq.astype(np.float32, copy=True)
        # Channels 1 (EDA) and 2 (TEMP) benefit from subject resting baseline centering
        if self.mode == "baseline_calibrated":
            for sid in np.unique(subject_ids):
                mask_base = (subject_ids == sid) & is_baseline_window
                if np.any(mask_base):
                    eda_mu = float(np.mean(out[mask_base, 1, :]))
                    temp_mu = float(np.mean(out[mask_base, 2, :]))
                    idx = subject_ids == sid
                    out[idx, 1, :] -= eda_mu
                    out[idx, 2, :] -= temp_mu
        Z = (out - self.seq_mean_) / self.seq_std_
        return np.clip(Z, -self.clip_zscore, self.clip_zscore).astype(np.float32)
