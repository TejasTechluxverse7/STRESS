"""Classical ML baselines (Random Forest, XGBoost, RBF-SVM) with nested group CV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, SVR, LinearSVC
from xgboost import XGBClassifier, XGBRegressor


def _select_best_clf(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> Any:
    """Nested GroupKFold hyperparameter selection inside training split ONLY."""
    c_cfg = cfg["models"]["classical"]
    unique_groups = np.unique(groups)
    n_splits = min(int(c_cfg.get("inner_cv_folds", 3)), len(unique_groups))

    candidates: list[dict[str, Any]] = []
    if name == "rf":
        for n_est in c_cfg.get("rf_n_estimators", [150, 300]):
            for md in c_cfg.get("rf_max_depth", [6, 12, None]):
                candidates.append({"n_estimators": n_est, "max_depth": md})
    elif name == "xgb":
        for n_est in c_cfg.get("xgb_n_estimators", [150, 300]):
            for md in c_cfg.get("xgb_max_depth", [3, 5]):
                for lr in c_cfg.get("xgb_learning_rate", [0.05, 0.1]):
                    candidates.append({"n_estimators": n_est, "max_depth": md, "learning_rate": lr})
    elif name == "svm":
        for c_val in c_cfg.get("svm_c", [0.3, 1.0, 3.0]):
            candidates.append({"C": c_val})
    else:
        raise ValueError(f"Unknown classical classifier: {name}")

    def _build(params: dict[str, Any]) -> Any:
        if name == "rf":
            return RandomForestClassifier(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                max_samples=0.6 if len(X) > 4000 else None,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )
        if name == "xgb":
            pos = max(float(np.sum(y == 1)), 1.0)
            neg = max(float(np.sum(y == 0)), 1.0)
            return XGBClassifier(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                learning_rate=params["learning_rate"],
                scale_pos_weight=neg / pos,
                tree_method="hist",
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=6,
            )
        if len(X) <= 3500:
            return SVC(
                C=params["C"],
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=seed,
            )
        # Nystroem RBF kernel approximation + calibrated LinearSVC scales linearly to N>20k
        return make_pipeline(
            Nystroem(kernel="rbf", n_components=min(250, len(X) - 1), random_state=seed),
            CalibratedClassifierCV(
                LinearSVC(C=params["C"], class_weight="balanced", dual=False, tol=1e-3, random_state=seed, max_iter=1000),
                cv=2,
            ),
        )

    if n_splits < 2 or len(candidates) == 1:
        clf = _build(candidates[0])
        clf.fit(X, y)
        return clf

    gkf = GroupKFold(n_splits=n_splits)
    best_score = -1.0
    best_params = candidates[0]

    for params in candidates:
        fold_scores = []
        for tr_i, va_i in gkf.split(X, y, groups):
            if len(np.unique(y[tr_i])) < 2 or len(np.unique(y[va_i])) < 2:
                continue
            clf = _build(params)
            clf.fit(X[tr_i], y[tr_i])
            probs = clf.predict_proba(X[va_i])[:, 1]
            fold_scores.append(roc_auc_score(y[va_i], probs))
        mean_sc = float(np.mean(fold_scores)) if fold_scores else 0.0
        if mean_sc > best_score:
            best_score = mean_sc
            best_params = params

    final_clf = _build(best_params)
    final_clf.fit(X, y)
    return final_clf


def _select_best_reg(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> Any:
    """Nested GroupKFold regression hyperparameter selection inside training split ONLY."""
    c_cfg = cfg["models"]["classical"]
    unique_groups = np.unique(groups)
    n_splits = min(int(c_cfg.get("inner_cv_folds", 3)), len(unique_groups))

    if name == "rf":
        candidates = [{"n_estimators": n, "max_depth": d} for n in c_cfg.get("rf_n_estimators", [80]) for d in c_cfg.get("rf_max_depth", [8, 14])]
        builder = lambda p: RandomForestRegressor(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            max_samples=0.45 if len(X) > 4000 else None,
            min_samples_leaf=5,
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "xgb":
        candidates = [{"n_estimators": n, "max_depth": d, "learning_rate": lr} for n in c_cfg.get("xgb_n_estimators", [100]) for d in [3, 5] for lr in c_cfg.get("xgb_learning_rate", [0.08])]
        builder = lambda p: XGBRegressor(n_estimators=p["n_estimators"], max_depth=p["max_depth"], learning_rate=p["learning_rate"], tree_method="hist", subsample=0.85, random_state=seed, n_jobs=6)
    else:
        candidates = [{"C": c} for c in c_cfg.get("svm_c", [0.5, 2.0])]
        def builder(p):
            if len(X) <= 3500:
                return SVR(C=p["C"], kernel="rbf")
            return make_pipeline(
                Nystroem(kernel="rbf", n_components=min(250, len(X) - 1), random_state=seed),
                Ridge(alpha=1.0 / max(float(p["C"]), 1e-3), random_state=seed),
            )

    if n_splits < 2 or len(candidates) == 1:
        reg = builder(candidates[0])
        reg.fit(X, y)
        return reg

    gkf = GroupKFold(n_splits=n_splits)
    best_rmse = float("inf")
    best_params = candidates[0]
    for params in candidates:
        rmses = []
        for tr_i, va_i in gkf.split(X, y, groups):
            reg = builder(params)
            reg.fit(X[tr_i], y[tr_i])
            preds = reg.predict(X[va_i])
            rmses.append(float(np.sqrt(mean_squared_error(y[va_i], preds))))
        m_rmse = float(np.mean(rmses)) if rmses else float("inf")
        if m_rmse < best_rmse:
            best_rmse = m_rmse
            best_params = params

    final_reg = builder(best_params)
    final_reg.fit(X, y)
    return final_reg


@dataclass
class ClassicalPredictions:
    p_stress: np.ndarray
    p_exertion: np.ndarray
    p_joint: np.ndarray
    exertion_intensity: np.ndarray


class ClassicalBaselineSuite:
    """Wrapper training separate stress, exertion, and intensity models per classical family."""

    def __init__(self, model_type: str, cfg: dict[str, Any], seed: int = 42) -> None:
        self.model_type = model_type
        self.cfg = cfg
        self.seed = seed
        self.stress_clf: Any = None
        self.exertion_clf: Any = None
        self.intensity_reg: Any = None
        self.stress_prior: float = 0.0
        self.exertion_prior: float = 0.0
        self.intensity_prior: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_stress: np.ndarray,
        y_exertion: np.ndarray,
        y_intensity: np.ndarray,
        subject_ids: np.ndarray,
    ) -> "ClassicalBaselineSuite":
        s_mask = y_stress >= 0
        e_mask = y_exertion >= 0
        i_mask = np.isfinite(y_intensity)

        if np.any(s_mask):
            self.stress_prior = float(np.mean(y_stress[s_mask]))
        if np.any(e_mask):
            self.exertion_prior = float(np.mean(y_exertion[e_mask]))
        if np.any(i_mask):
            self.intensity_prior = float(np.mean(y_intensity[i_mask]))

        if np.sum(s_mask) > 0 and len(np.unique(y_stress[s_mask])) == 2:
            self.stress_clf = _select_best_clf(
                self.model_type, X_train[s_mask], y_stress[s_mask], subject_ids[s_mask], self.cfg, self.seed
            )
        if np.sum(e_mask) > 0 and len(np.unique(y_exertion[e_mask])) == 2:
            self.exertion_clf = _select_best_clf(
                self.model_type, X_train[e_mask], y_exertion[e_mask], subject_ids[e_mask], self.cfg, self.seed + 1
            )
        if np.sum(i_mask) > 10:
            self.intensity_reg = _select_best_reg(
                self.model_type, X_train[i_mask], y_intensity[i_mask], subject_ids[i_mask], self.cfg, self.seed + 2
            )
        return self

    def predict(self, X: np.ndarray) -> ClassicalPredictions:
        n = len(X)
        p_s = (
            self.stress_clf.predict_proba(X)[:, 1].astype(np.float32)
            if self.stress_clf is not None
            else np.full(n, self.stress_prior, dtype=np.float32)
        )
        p_e = (
            self.exertion_clf.predict_proba(X)[:, 1].astype(np.float32)
            if self.exertion_clf is not None
            else np.full(n, self.exertion_prior, dtype=np.float32)
        )
        intens = (
            np.clip(self.intensity_reg.predict(X), 0.0, 1.0).astype(np.float32)
            if self.intensity_reg is not None
            else np.full(n, self.intensity_prior, dtype=np.float32)
        )
        # Classical baselines assume factorized joint probability p(S=1, E=1) = p(S)*p(E)
        p_joint = (p_s * p_e).astype(np.float32)
        return ClassicalPredictions(
            p_stress=p_s,
            p_exertion=p_e,
            p_joint=p_joint,
            exertion_intensity=intens,
        )
