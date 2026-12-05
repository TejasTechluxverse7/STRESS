"""Shortcut baselines for Confound Audit under strict Leave-One-Subject-Out (LOSO)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


@dataclass
class ShortcutPredictions:
    """Predictions produced by a single-confound or combined-confound shortcut baseline."""

    p_stress: np.ndarray
    p_exertion: np.ndarray


def build_protocol_position_features(
    window_start_sec: np.ndarray,
    subject_ids: np.ndarray,
) -> np.ndarray:
    """Compute [window_start_sec, relative_session_position] strictly per subject."""
    starts = np.asarray(window_start_sec, dtype=np.float32)
    rel = np.zeros_like(starts, dtype=np.float32)
    for sid in np.unique(subject_ids):
        m = subject_ids == sid
        s_sub = starts[m]
        span = float(np.max(s_sub) - np.min(s_sub))
        if span > 1e-6:
            rel[m] = (s_sub - float(np.min(s_sub))) / span
    return np.column_stack([starts, rel]).astype(np.float32)


class ShortcutAuditModel:
    """Leakage-free shortcut classifier auditing non-physiological confounds under LOSO.

    Supported shortcut_type values:
      - 'protocol_position': raw elapsed time + relative session progress
      - 'dataset_id': binary dataset identity (wesad=0 vs ppg_dalia=1)
      - 'acc_only': strictly wrist accelerometer kinematics (no HR/EDA/TEMP)
      - 'subject_id': OneHotEncoder(handle_unknown='ignore') on training subject IDs
      - 'all_confounds': combined protocol position + dataset_id + ACC features
    """

    def __init__(self, shortcut_type: str, seed: int = 42) -> None:
        valid = {"protocol_position", "dataset_id", "acc_only", "subject_id", "all_confounds"}
        if shortcut_type not in valid:
            raise ValueError(f"Unknown shortcut_type '{shortcut_type}', expected one of {valid}")
        self.shortcut_type = shortcut_type
        self.seed = seed
        self.encoder: OneHotEncoder | None = None
        self.stress_clf: Any = None
        self.exertion_clf: Any = None
        self.stress_prior: float = 0.0
        self.exertion_prior: float = 0.0

    def _build_design(
        self,
        X_acc: np.ndarray,
        window_start_sec: np.ndarray,
        dataset_ids: np.ndarray,
        subject_ids: np.ndarray,
        fit_encoder: bool = False,
    ) -> np.ndarray:
        if self.shortcut_type == "protocol_position":
            return build_protocol_position_features(window_start_sec, subject_ids)
        if self.shortcut_type == "dataset_id":
            return (dataset_ids == "ppg_dalia").astype(np.float32).reshape(-1, 1)
        if self.shortcut_type == "acc_only":
            return X_acc.astype(np.float32)
        if self.shortcut_type == "subject_id":
            s_col = np.asarray(subject_ids, dtype=str).reshape(-1, 1)
            if fit_encoder:
                self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                return self.encoder.fit_transform(s_col).astype(np.float32)
            assert self.encoder is not None
            return self.encoder.transform(s_col).astype(np.float32)
        # all_confounds
        pos = build_protocol_position_features(window_start_sec, subject_ids)
        ds = (dataset_ids == "ppg_dalia").astype(np.float32).reshape(-1, 1)
        return np.hstack([pos, ds, X_acc.astype(np.float32)]).astype(np.float32)

    def _fit_binary(self, X_sub: np.ndarray, y_sub: np.ndarray, seed_off: int) -> Any:
        if self.shortcut_type in ("dataset_id", "subject_id"):
            clf = LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=500, random_state=self.seed + seed_off
            )
            clf.fit(X_sub, y_sub)
            return clf
        pos = max(float(np.sum(y_sub == 1)), 1.0)
        neg = max(float(np.sum(y_sub == 0)), 1.0)
        clf = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.08,
            scale_pos_weight=neg / pos,
            tree_method="hist",
            subsample=0.85,
            eval_metric="logloss",
            random_state=self.seed + seed_off,
            n_jobs=4,
        )
        clf.fit(X_sub, y_sub)
        return clf

    def fit(
        self,
        X_acc_train: np.ndarray,
        window_start_train: np.ndarray,
        dataset_ids_train: np.ndarray,
        subject_ids_train: np.ndarray,
        y_stress_train: np.ndarray,
        y_exertion_train: np.ndarray,
    ) -> "ShortcutAuditModel":
        X_des = self._build_design(
            X_acc_train, window_start_train, dataset_ids_train, subject_ids_train, fit_encoder=True
        )
        s_m = y_stress_train >= 0
        e_m = y_exertion_train >= 0
        if np.any(s_m):
            self.stress_prior = float(np.mean(y_stress_train[s_m]))
        if np.any(e_m):
            self.exertion_prior = float(np.mean(y_exertion_train[e_m]))

        if np.any(s_m) and len(np.unique(y_stress_train[s_m])) == 2:
            self.stress_clf = self._fit_binary(X_des[s_m], y_stress_train[s_m], seed_off=0)
        if np.any(e_m) and len(np.unique(y_exertion_train[e_m])) == 2:
            self.exertion_clf = self._fit_binary(X_des[e_m], y_exertion_train[e_m], seed_off=1)
        return self

    def predict(
        self,
        X_acc: np.ndarray,
        window_start_sec: np.ndarray,
        dataset_ids: np.ndarray,
        subject_ids: np.ndarray,
    ) -> ShortcutPredictions:
        X_des = self._build_design(
            X_acc, window_start_sec, dataset_ids, subject_ids, fit_encoder=False
        )
        n = len(X_des)
        p_s = (
            self.stress_clf.predict_proba(X_des)[:, 1].astype(np.float32)
            if self.stress_clf is not None
            else np.full(n, self.stress_prior, dtype=np.float32)
        )
        p_e = (
            self.exertion_clf.predict_proba(X_des)[:, 1].astype(np.float32)
            if self.exertion_clf is not None
            else np.full(n, self.exertion_prior, dtype=np.float32)
        )
        return ShortcutPredictions(p_stress=p_s, p_exertion=p_e)
