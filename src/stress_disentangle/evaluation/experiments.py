"""Comprehensive scientific validation suite implementing all 11 research experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..causal.temporal_causal import compute_transfer_entropy_matrix, run_pcmci_panel
from ..data.schema import WindowedDataset
from ..features.pipeline import PHYSIOLOGICAL_TARGET_NAMES
from ..models.activity_physiology import ActivityPhysiologyPredictor
from ..models.classical_baselines import ClassicalBaselineSuite
from ..models.deep_baselines import DeepBaselineTrainer
from ..models.disentangled_model import DisentangledTrainer
from ..models.losses import normalized_hsic_rbf
from ..models.residuals import compute_physiological_residuals
from ..preprocessing.normalization import LeakageSafeNormalizer
from .metrics import (
    bootstrap_subject_ci,
    compute_binary_metrics,
    compute_regression_metrics,
    paired_significance_test,
)
from .splits import assert_disjoint_subject_splits, iter_loso_splits


@dataclass
class FoldPreparedData:
    """Normalized feature, sequence, activity-physiology, and residual tensors for one fold."""

    X_train: np.ndarray
    X_test: np.ndarray
    X_seq_train: np.ndarray
    X_seq_test: np.ndarray
    x_act_train: np.ndarray
    x_act_test: np.ndarray
    x_phys_train: np.ndarray
    x_phys_test: np.ndarray
    mu_train: np.ndarray
    var_train: np.ndarray
    mu_test: np.ndarray
    var_test: np.ndarray
    r_train: np.ndarray
    r_test: np.ndarray
    res_summary_train: dict[str, np.ndarray]
    res_summary_test: dict[str, np.ndarray]
    act_indices: list[int]
    phys_indices: list[int]
    phys_target_in_xphys: list[int]
    normalizer: LeakageSafeNormalizer
    act_phys_model: ActivityPhysiologyPredictor


def get_feature_split_indices(
    dataset: WindowedDataset,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Return (act_indices, phys_indices, phys_target_indices, phys_target_in_xphys)."""
    fg = dataset.feature_groups
    act_idx = sorted(fg.get("activity", []))
    phys_idx = sorted(fg.get("bvp_hrv", []) + fg.get("eda", []) + fg.get("temp", []))
    name_to_idx = {n: i for i, n in enumerate(dataset.feature_names)}
    phys_target_idx = [name_to_idx[n] for n in PHYSIOLOGICAL_TARGET_NAMES if n in name_to_idx]
    phys_pos_map = {orig_i: pos for pos, orig_i in enumerate(phys_idx)}
    phys_target_in_xphys = [phys_pos_map[i] for i in phys_target_idx]
    return act_idx, phys_idx, phys_target_idx, phys_target_in_xphys


def prepare_fold_data(
    dataset: WindowedDataset,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    normalizer_mode: str | None = None,
    include_seq: bool = True,
    device: torch.device | None = None,
) -> FoldPreparedData:
    """Fit LeakageSafeNormalizer and ActivityPhysiologyPredictor strictly on train_mask."""
    assert_disjoint_subject_splits(
        dataset.subject_ids, train_mask, test_mask, is_real=dataset.is_real
    )
    norm_cfg = cfg["normalization"]
    mode = normalizer_mode or str(norm_cfg.get("mode", "baseline_calibrated"))
    normalizer = LeakageSafeNormalizer(
        mode=mode,
        clip_zscore=float(norm_cfg.get("clip_zscore", 8.0)),
        baseline_min_windows=int(norm_cfg.get("baseline_min_windows", 3)),
    )
    normalizer.fit(
        dataset.X_features,
        dataset.feature_groups,
        dataset.subject_ids,
        dataset.is_baseline_window,
        train_mask=train_mask,
        X_seq=dataset.X_seq if include_seq else None,
    )

    X_train = normalizer.transform(
        dataset.X_features[train_mask],
        dataset.subject_ids[train_mask],
        dataset.is_baseline_window[train_mask],
    )
    X_test = normalizer.transform(
        dataset.X_features[test_mask],
        dataset.subject_ids[test_mask],
        dataset.is_baseline_window[test_mask],
    )

    if include_seq:
        X_seq_train = normalizer.transform_seq(
            dataset.X_seq[train_mask],
            dataset.subject_ids[train_mask],
            dataset.is_baseline_window[train_mask],
        )
        X_seq_test = normalizer.transform_seq(
            dataset.X_seq[test_mask],
            dataset.subject_ids[test_mask],
            dataset.is_baseline_window[test_mask],
        )
    else:
        X_seq_train = np.empty((0,), dtype=np.float32)
        X_seq_test = np.empty((0,), dtype=np.float32)

    act_idx, phys_idx, phys_target_idx, phys_target_in_xphys = get_feature_split_indices(dataset)
    x_act_tr = X_train[:, act_idx]
    x_act_te = X_test[:, act_idx]
    x_phys_tr = X_train[:, phys_idx]
    x_phys_te = X_test[:, phys_idx]
    y_phys_tr = X_train[:, phys_target_idx]
    y_phys_te = X_test[:, phys_target_idx]

    # Train activity-conditioned physiological model STRICTLY on non-stress training data
    nonstress_tr = dataset.y_stress[train_mask] != 1
    if not np.any(nonstress_tr):
        nonstress_tr = np.ones(len(X_train), dtype=bool)
    ap_model = ActivityPhysiologyPredictor(
        in_dim=len(act_idx),
        out_dim=len(phys_target_idx),
        cfg=cfg,
        device=device,
        seed=seed,
    )
    ap_model.fit(x_act_tr[nonstress_tr], y_phys_tr[nonstress_tr])

    mu_tr, var_tr = ap_model.predict(x_act_tr)
    mu_te, var_te = ap_model.predict(x_act_te)
    target_names = [dataset.feature_names[i] for i in phys_target_idx]
    r_tr, sum_tr = compute_physiological_residuals(y_phys_tr, mu_tr, var_tr, target_names)
    r_te, sum_te = compute_physiological_residuals(y_phys_te, mu_te, var_te, target_names)

    return FoldPreparedData(
        X_train=X_train,
        X_test=X_test,
        X_seq_train=X_seq_train,
        X_seq_test=X_seq_test,
        x_act_train=x_act_tr,
        x_act_test=x_act_te,
        x_phys_train=x_phys_tr,
        x_phys_test=x_phys_te,
        mu_train=mu_tr,
        var_train=var_tr,
        mu_test=mu_te,
        var_test=var_te,
        r_train=r_tr,
        r_test=r_te,
        res_summary_train=sum_tr,
        res_summary_test=sum_te,
        act_indices=act_idx,
        phys_indices=phys_idx,
        phys_target_in_xphys=phys_target_in_xphys,
        normalizer=normalizer,
        act_phys_model=ap_model,
    )


def _summarize_model_oof(
    dataset: WindowedDataset,
    oof: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Compute pooled, subject-level CIs, confusion, and stress-vs-exercise FPR from OOF preds."""
    seed = int(cfg["experiment"]["seed"])
    n_boot = int(cfg["evaluation"].get("n_bootstrap", 1000))
    ci_lvl = float(cfg["evaluation"].get("ci_level", 0.95))

    s_mask = dataset.y_stress >= 0
    e_mask = dataset.y_exertion >= 0
    i_mask = np.isfinite(dataset.y_intensity)

    stress_pooled = (
        compute_binary_metrics(dataset.y_stress[s_mask], oof["p_stress"][s_mask])
        if np.any(s_mask)
        else {}
    )
    exert_pooled = (
        compute_binary_metrics(dataset.y_exertion[e_mask], oof["p_exertion"][e_mask])
        if np.any(e_mask)
        else {}
    )
    intens_pooled = (
        compute_regression_metrics(dataset.y_intensity[i_mask], oof["exertion_intensity"][i_mask])
        if np.any(i_mask)
        else {}
    )

    # Subject-level distributions
    subj_stress_auroc, subj_stress_f1 = [], []
    subj_exert_auroc, subj_exert_f1 = [], []
    subj_intens_rmse = []
    subj_ex_stress_fpr, subj_stress_ex_fpr = [], []

    for sid in sorted(set(str(s) for s in np.unique(dataset.subject_ids))):
        sm = dataset.subject_ids == sid
        if np.any(sm & s_mask) and len(np.unique(dataset.y_stress[sm & s_mask])) == 2:
            m = compute_binary_metrics(dataset.y_stress[sm & s_mask], oof["p_stress"][sm & s_mask])
            subj_stress_auroc.append(m["auroc"])
            subj_stress_f1.append(m["f1"])
        # Stress-induced false exertion alarm on WESAD stress windows
        wesad_stress_m = sm & (dataset.y_stress == 1) & (dataset.y_exertion == 0)
        if np.any(wesad_stress_m):
            subj_stress_ex_fpr.append(float(np.mean(oof["p_exertion"][wesad_stress_m] >= 0.5)))

        if np.any(sm & e_mask) and len(np.unique(dataset.y_exertion[sm & e_mask])) == 2:
            m = compute_binary_metrics(dataset.y_exertion[sm & e_mask], oof["p_exertion"][sm & e_mask])
            subj_exert_auroc.append(m["auroc"])
            subj_exert_f1.append(m["f1"])
        if np.any(sm & i_mask):
            rm = compute_regression_metrics(
                dataset.y_intensity[sm & i_mask], oof["exertion_intensity"][sm & i_mask]
            )
            subj_intens_rmse.append(rm["rmse"])
        # Exercise-induced false stress alarm on non-stress physical exertion (PPG-DaLiA exertion=1)
        dalia_ex_m = sm & (dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1)
        if np.any(dalia_ex_m):
            subj_ex_stress_fpr.append(float(np.mean(oof["p_stress"][dalia_ex_m] >= 0.5)))

    # Pooled Stress vs Exercise confusion metrics
    dalia_all_ex = (dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1)
    ex_stress_fpr = float(np.mean(oof["p_stress"][dalia_all_ex] >= 0.5)) if np.any(dalia_all_ex) else float("nan")
    ex_mean_p_stress = float(np.mean(oof["p_stress"][dalia_all_ex])) if np.any(dalia_all_ex) else float("nan")

    wesad_all_stress = (dataset.y_stress == 1) & (dataset.y_exertion == 0)
    stress_ex_fpr = float(np.mean(oof["p_exertion"][wesad_all_stress] >= 0.5)) if np.any(wesad_all_stress) else float("nan")

    # Joint specificity on real non-mixed observations (both S and E known and not simultaneously 1)
    real_nonmixed = (s_mask & e_mask) & ~((dataset.y_stress == 1) & (dataset.y_exertion == 1))
    joint_real_fpr = float(np.mean(oof["p_joint"][real_nonmixed] >= 0.5)) if np.any(real_nonmixed) else float("nan")

    summary = {
        "stress_pooled": stress_pooled,
        "exertion_pooled": exert_pooled,
        "intensity_pooled": intens_pooled,
        "stress_subject_auroc": bootstrap_subject_ci(subj_stress_auroc, n_boot, ci_lvl, seed),
        "stress_subject_f1": bootstrap_subject_ci(subj_stress_f1, n_boot, ci_lvl, seed),
        "exertion_subject_auroc": bootstrap_subject_ci(subj_exert_auroc, n_boot, ci_lvl, seed),
        "exertion_subject_f1": bootstrap_subject_ci(subj_exert_f1, n_boot, ci_lvl, seed),
        "intensity_subject_rmse": bootstrap_subject_ci(subj_intens_rmse, n_boot, ci_lvl, seed),
        "confusion_analysis": {
            "exercise_induced_stress_fpr": ex_stress_fpr,
            "exercise_mean_p_stress": ex_mean_p_stress,
            "exercise_stress_fpr_ci": bootstrap_subject_ci(subj_ex_stress_fpr, n_boot, ci_lvl, seed),
            "stress_induced_exertion_fpr": stress_ex_fpr,
            "stress_exertion_fpr_ci": bootstrap_subject_ci(subj_stress_ex_fpr, n_boot, ci_lvl, seed),
            "real_nonmixed_joint_fpr": joint_real_fpr,
        },
    }
    subj_vecs = {
        "stress_auroc": subj_stress_auroc,
        "stress_f1": subj_stress_f1,
        "exertion_auroc": subj_exert_auroc,
        "exertion_f1": subj_exert_f1,
        "intensity_rmse": subj_intens_rmse,
        "ex_stress_fpr": subj_ex_stress_fpr,
    }
    return summary, subj_vecs


def run_loso_benchmark(
    dataset: WindowedDataset,
    cfg: dict[str, Any],
    models_to_run: list[str] | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run strict LOSO evaluation across classical, deep sequence, and disentangled models."""
    seed = int(cfg["experiment"]["seed"])
    if models_to_run is None:
        models_to_run = ["rf", "xgb", "svm", "1d_cnn", "cnn_lstm", "transformer", "disentangled_full"]

    n = len(dataset.y_stress)
    oof_preds: dict[str, dict[str, np.ndarray]] = {
        m: {
            "p_stress": np.zeros(n, dtype=np.float32),
            "p_exertion": np.zeros(n, dtype=np.float32),
            "p_joint": np.zeros(n, dtype=np.float32),
            "exertion_intensity": np.zeros(n, dtype=np.float32),
        }
        for m in models_to_run
    }

    # Diagnostic OOF buffers for Disentangled model & Activity-Physiology residuals
    z_act_dim = int(cfg["models"]["disentangled"]["z_activity_dim"])
    z_aff_dim = int(cfg["models"]["disentangled"]["z_affect_dim"])
    n_phys_targets = len(PHYSIOLOGICAL_TARGET_NAMES)
    oof_latents = {
        "z_activity": np.zeros((n, z_act_dim), dtype=np.float32),
        "z_affect": np.zeros((n, z_aff_dim), dtype=np.float32),
        "residuals": np.zeros((n, n_phys_targets), dtype=np.float32),
        "mu_phys": np.zeros((n, n_phys_targets), dtype=np.float32),
        "var_phys": np.zeros((n, n_phys_targets), dtype=np.float32),
        "y_phys_obs": np.zeros((n, n_phys_targets), dtype=np.float32),
        "residual_l2_excess": np.zeros(n, dtype=np.float32),
        "residual_autonomic_index": np.zeros(n, dtype=np.float32),
    }

    need_seq = any(m in ("1d_cnn", "cnn_lstm", "transformer") for m in models_to_run)
    domain_arr = (dataset.dataset_ids == "ppg_dalia").astype(np.int64)
    _, _, phys_target_idx, _ = get_feature_split_indices(dataset)

    attn_profiles: dict[str, list[np.ndarray]] = {"stress": [], "exertion": [], "baseline": []}
    last_fold_artifacts: dict[str, Any] = {}
    fold_nhsic_vals: list[float] = []

    folds_list = list(iter_loso_splits(dataset.subject_ids, dataset.dataset_ids, is_real=dataset.is_real))
    for fold in folds_list:
        print(f"  [LOSO] Fold {fold.fold_idx + 1}/{len(folds_list)} (held-out: {fold.test_subject})", flush=True)
        tr = fold.train_mask
        te = fold.test_mask
        fold_seed = seed + fold.fold_idx

        prep = prepare_fold_data(
            dataset, tr, te, cfg=cfg, seed=fold_seed, include_seq=need_seq, device=device
        )

        oof_latents["residuals"][te] = prep.r_test
        oof_latents["mu_phys"][te] = prep.mu_test
        oof_latents["var_phys"][te] = prep.var_test
        oof_latents["y_phys_obs"][te] = prep.X_test[:, phys_target_idx]
        oof_latents["residual_l2_excess"][te] = prep.res_summary_test["residual_l2_excess"]
        if "residual_autonomic_index" in prep.res_summary_test:
            oof_latents["residual_autonomic_index"][te] = prep.res_summary_test["residual_autonomic_index"]

        for m_name in models_to_run:
            if m_name in ("rf", "xgb", "svm"):
                clf = ClassicalBaselineSuite(m_name, cfg, seed=fold_seed)
                clf.fit(
                    prep.X_train,
                    dataset.y_stress[tr],
                    dataset.y_exertion[tr],
                    dataset.y_intensity[tr],
                    dataset.subject_ids[tr],
                )
                pred = clf.predict(prep.X_test)
                oof_preds[m_name]["p_stress"][te] = pred.p_stress
                oof_preds[m_name]["p_exertion"][te] = pred.p_exertion
                oof_preds[m_name]["p_joint"][te] = pred.p_joint
                oof_preds[m_name]["exertion_intensity"][te] = pred.exertion_intensity
                if m_name == "xgb" and fold.fold_idx == 0:
                    last_fold_artifacts["xgb_model"] = clf
                    last_fold_artifacts["X_train_fold0"] = prep.X_train
                    last_fold_artifacts["X_test_fold0"] = prep.X_test

            elif m_name in ("1d_cnn", "cnn_lstm", "transformer"):
                trainer = DeepBaselineTrainer(
                    arch=m_name,
                    cfg=cfg,
                    in_channels=prep.X_seq_train.shape[1],
                    seq_len=prep.X_seq_train.shape[2],
                    device=device,
                    seed=fold_seed,
                )
                trainer.fit(
                    prep.X_seq_train,
                    dataset.y_stress[tr],
                    dataset.y_exertion[tr],
                    dataset.y_intensity[tr],
                )
                pred = trainer.predict(prep.X_seq_test)
                oof_preds[m_name]["p_stress"][te] = pred["p_stress"]
                oof_preds[m_name]["p_exertion"][te] = pred["p_exertion"]
                oof_preds[m_name]["p_joint"][te] = pred["p_joint"]
                oof_preds[m_name]["exertion_intensity"][te] = pred["exertion_intensity"]
                if m_name == "transformer":
                    attn = pred["attn_weights"]
                    if np.any(dataset.y_stress[te] == 1):
                        attn_profiles["stress"].append(np.mean(attn[dataset.y_stress[te] == 1], axis=0))
                    if np.any(dataset.y_exertion[te] == 1):
                        attn_profiles["exertion"].append(np.mean(attn[dataset.y_exertion[te] == 1], axis=0))
                    if np.any(dataset.is_baseline_window[te]):
                        attn_profiles["baseline"].append(np.mean(attn[dataset.is_baseline_window[te]], axis=0))

            elif m_name == "disentangled_full":
                d_trainer = DisentangledTrainer(
                    act_dim=prep.x_act_train.shape[1],
                    phys_dim=prep.x_phys_train.shape[1],
                    res_dim=prep.r_train.shape[1],
                    phys_target_indices=prep.phys_target_in_xphys,
                    cfg=cfg,
                    device=device,
                    seed=fold_seed,
                )
                hist = d_trainer.fit(
                    prep.x_act_train,
                    prep.x_phys_train,
                    prep.r_train,
                    prep.mu_train,
                    prep.var_train,
                    dataset.y_stress[tr],
                    dataset.y_exertion[tr],
                    dataset.y_intensity[tr],
                    domain_arr[tr],
                )
                pred = d_trainer.predict(prep.x_act_test, prep.x_phys_test, prep.r_test, var_phys=prep.var_test)
                oof_preds[m_name]["p_stress"][te] = pred["p_stress"]
                oof_preds[m_name]["p_exertion"][te] = pred["p_exertion"]
                oof_preds[m_name]["p_joint"][te] = pred["p_joint"]
                oof_preds[m_name]["exertion_intensity"][te] = pred["exertion_intensity"]
                oof_latents["z_activity"][te] = pred["z_activity"]
                oof_latents["z_affect"][te] = pred["z_affect"]
                with torch.no_grad():
                    fold_hsic = float(
                        normalized_hsic_rbf(
                            torch.from_numpy(pred["z_activity"]),
                            torch.from_numpy(pred["z_affect"]),
                        ).item()
                    )
                fold_nhsic_vals.append(fold_hsic)
                if fold.fold_idx == 0:
                    last_fold_artifacts["disentangled_trainer"] = d_trainer
                    last_fold_artifacts["fold0_prep"] = prep
                    last_fold_artifacts["fold0_history"] = hist
                    last_fold_artifacts["fold0_test_mask"] = te
                    last_fold_artifacts["fold0_train_mask"] = tr

    summaries: dict[str, Any] = {}
    subj_vectors: dict[str, dict[str, list[float]]] = {}
    for m_name in models_to_run:
        summaries[m_name], subj_vectors[m_name] = _summarize_model_oof(
            dataset, oof_preds[m_name], cfg
        )

    # Paired statistical significance tests vs proposed Disentangled-Full
    sig_tests: dict[str, Any] = {}
    if "disentangled_full" in models_to_run:
        ref = subj_vectors["disentangled_full"]
        for m_name in models_to_run:
            if m_name == "disentangled_full":
                continue
            sig_tests[m_name] = {
                "stress_auroc": paired_significance_test(ref["stress_auroc"], subj_vectors[m_name]["stress_auroc"]),
                "exertion_auroc": paired_significance_test(ref["exertion_auroc"], subj_vectors[m_name]["exertion_auroc"]),
                "ex_stress_fpr": paired_significance_test(ref["ex_stress_fpr"], subj_vectors[m_name]["ex_stress_fpr"]),
                "intensity_rmse": paired_significance_test(ref["intensity_rmse"], subj_vectors[m_name]["intensity_rmse"]),
            }

    attn_summary = {
        k: np.mean(np.stack(v, axis=0), axis=0).tolist() if v else []
        for k, v in attn_profiles.items()
    }

    return {
        "summaries": summaries,
        "significance_tests": sig_tests,
        "oof_preds": oof_preds,
        "oof_latents": oof_latents,
        "fold_nhsic_vals": fold_nhsic_vals,
        "subj_vectors": subj_vectors,
        "attention_profiles": attn_summary,
        "fold0_artifacts": last_fold_artifacts,
    }


def run_ablation_study(
    dataset: WindowedDataset,
    cfg: dict[str, Any],
    ablation_cfgs: dict[str, Any],
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run controlled LOSO ablation across all architectural and loss components."""
    seed = int(cfg["experiment"]["seed"])
    n = len(dataset.y_stress)
    domain_arr = (dataset.dataset_ids == "ppg_dalia").astype(np.int64)
    z_act_dim = int(cfg["models"]["disentangled"]["z_activity_dim"])
    z_aff_dim = int(cfg["models"]["disentangled"]["z_affect_dim"])

    results: dict[str, Any] = {}
    folds = list(iter_loso_splits(dataset.subject_ids, dataset.dataset_ids, is_real=dataset.is_real))
    # Cache fold normalizations once so ablations compare identically preprocessed splits
    fold_preps = {
        f.fold_idx: prepare_fold_data(
            dataset, f.train_mask, f.test_mask, cfg=cfg, seed=seed + f.fold_idx, include_seq=False, device=device
        )
        for f in folds
    }

    for abl_name, abl_params in ablation_cfgs.items():
        print(f"  [Ablation] {abl_name} ({len(folds)} folds)", flush=True)
        oof = {
            "p_stress": np.zeros(n, dtype=np.float32),
            "p_exertion": np.zeros(n, dtype=np.float32),
            "p_joint": np.zeros(n, dtype=np.float32),
            "exertion_intensity": np.zeros(n, dtype=np.float32),
        }
        z_act_all = np.zeros((n, z_act_dim), dtype=np.float32)
        z_aff_all = np.zeros((n, z_aff_dim), dtype=np.float32)
        abl_fold_hsics: list[float] = []

        for fold in folds:
            tr, te = fold.train_mask, fold.test_mask
            prep = fold_preps[fold.fold_idx]
            trainer = DisentangledTrainer(
                act_dim=prep.x_act_train.shape[1],
                phys_dim=prep.x_phys_train.shape[1],
                res_dim=prep.r_train.shape[1],
                phys_target_indices=prep.phys_target_in_xphys,
                cfg=cfg,
                override_params=abl_params,
                device=device,
                seed=seed + fold.fold_idx,
            )
            trainer.fit(
                prep.x_act_train,
                prep.x_phys_train,
                prep.r_train,
                prep.mu_train,
                prep.var_train,
                dataset.y_stress[tr],
                dataset.y_exertion[tr],
                dataset.y_intensity[tr],
                domain_arr[tr],
            )
            pred = trainer.predict(prep.x_act_test, prep.x_phys_test, prep.r_test)
            oof["p_stress"][te] = pred["p_stress"]
            oof["p_exertion"][te] = pred["p_exertion"]
            oof["p_joint"][te] = pred["p_joint"]
            oof["exertion_intensity"][te] = pred["exertion_intensity"]
            z_act_all[te] = pred["z_activity"]
            z_aff_all[te] = pred["z_affect"]
            with torch.no_grad():
                abl_fold_hsics.append(
                    float(
                        normalized_hsic_rbf(
                            torch.from_numpy(pred["z_activity"]),
                            torch.from_numpy(pred["z_affect"]),
                        ).item()
                    )
                )

        summary, _ = _summarize_model_oof(dataset, oof, cfg)
        summary["description"] = abl_params.get("description", abl_name)
        summary["test_oof_hsic"] = float(np.mean(abl_fold_hsics)) if abl_fold_hsics else float("nan")
        results[abl_name] = summary

    return results


def evaluate_latent_disentanglement_and_counterfactuals(
    dataset: WindowedDataset,
    loso_res: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run per-fold LOSO nHSIC, coherent held-out latent probes, and counterfactual tests."""
    seed = int(cfg["experiment"]["seed"])
    rng = np.random.default_rng(seed)
    n_boot = int(cfg["evaluation"].get("n_bootstrap", 1000))
    ci_lvl = float(cfg["evaluation"].get("ci_level", 0.95))

    fold_nhsic_vals = loso_res.get("fold_nhsic_vals", [])
    loso_nhsic_ci = bootstrap_subject_ci(fold_nhsic_vals, n_boot, ci_lvl, seed)

    # Build a multi-subject held-out evaluation split (3 WESAD + 3 DaLiA unseen subjects)
    # so latent probes, UMAP geometry, and counterfactual swaps share ONE coherent coordinate frame.
    subjs = sorted(set(str(s) for s in np.unique(dataset.subject_ids)))
    w_hold = [s for s in subjs if s.startswith("wesad_")][:3]
    d_hold = [s for s in subjs if s.startswith("dalia_")][:3]
    hold_subjs = set(w_hold + d_hold)
    te_mask = np.isin(dataset.subject_ids, list(hold_subjs)) & dataset.is_real
    tr_mask = (~te_mask) & dataset.is_real
    assert_disjoint_subject_splits(dataset.subject_ids, tr_mask, te_mask, is_real=dataset.is_real)

    prep = prepare_fold_data(dataset, tr_mask, te_mask, cfg=cfg, seed=seed + 77, include_seq=False, device=device)
    dom_arr = (dataset.dataset_ids == "ppg_dalia").astype(np.int64)
    trainer = DisentangledTrainer(
        act_dim=prep.x_act_train.shape[1],
        phys_dim=prep.x_phys_train.shape[1],
        res_dim=prep.r_train.shape[1],
        phys_target_indices=prep.phys_target_in_xphys,
        cfg=cfg,
        device=device,
        seed=seed + 77,
    )
    trainer.fit(
        prep.x_act_train,
        prep.x_phys_train,
        prep.r_train,
        prep.mu_train,
        prep.var_train,
        dataset.y_stress[tr_mask],
        dataset.y_exertion[tr_mask],
        dataset.y_intensity[tr_mask],
        dom_arr[tr_mask],
    )
    te_pred = trainer.predict(prep.x_act_test, prep.x_phys_test, prep.r_test)
    z_act = te_pred["z_activity"]
    z_aff = te_pred["z_affect"]
    ds_te = dataset.subset(te_mask)

    idx_sub = np.arange(len(z_act))
    if len(idx_sub) > 2500:
        idx_sub = np.sort(rng.choice(idx_sub, size=2500, replace=False))
    with torch.no_grad():
        heldout_nhsic = float(
            normalized_hsic_rbf(
                torch.from_numpy(z_act[idx_sub]), torch.from_numpy(z_aff[idx_sub])
            ).item()
        )

    def _cv_probe_auroc(Z: np.ndarray, y: np.ndarray) -> float:
        valid = y >= 0
        Zv, yv = Z[valid], y[valid]
        if len(np.unique(yv)) < 2 or len(yv) < 20:
            return float("nan")
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        scores = []
        for tr_i, te_i in skf.split(Zv, yv):
            clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
            clf.fit(Zv[tr_i], yv[tr_i])
            p = clf.predict_proba(Zv[te_i])[:, 1]
            scores.append(roc_auc_score(yv[te_i], p))
        return float(np.mean(scores))

    stress_from_aff = _cv_probe_auroc(z_aff, ds_te.y_stress)
    stress_from_act = _cv_probe_auroc(z_act, ds_te.y_stress)
    exert_from_act = _cv_probe_auroc(z_act, ds_te.y_exertion)
    exert_from_aff = _cv_probe_auroc(z_aff, ds_te.y_exertion)

    sed_rest = ds_te.is_baseline_window
    dom_y = np.where(sed_rest, (ds_te.dataset_ids == "ppg_dalia").astype(np.int32), -1)
    domain_from_aff_rest = _cv_probe_auroc(z_aff, dom_y)

    # Counterfactual Latent Swapping Consistency on held-out test subjects in SAME latent coordinate frame
    cf_metrics: dict[str, Any] = {"available": False}
    model = trainer.model
    model.eval()
    s_idx = np.where(ds_te.y_stress >= 0)[0]
    e_idx = np.where(ds_te.y_exertion >= 0)[0]
    n_cf = min(800, len(s_idx), len(e_idx))
    if n_cf >= 20:
        sel_s = rng.choice(s_idx, size=n_cf, replace=False)
        sel_e = rng.choice(e_idx, size=n_cf, replace=False)

        with torch.no_grad():
            za_e = torch.from_numpy(z_act[sel_e]).float().to(trainer.device)
            zf_s = torch.from_numpy(z_aff[sel_s]).float().to(trainer.device)
            xa_e_t = torch.from_numpy(prep.x_act_test[sel_e]).float().to(trainer.device)
            mu_e_t = torch.from_numpy(prep.mu_test[sel_e]).float().to(trainer.device)
            var_e_t = torch.from_numpy(prep.var_test[sel_e]).float().to(trainer.device)

            x_phys_cf = model.decode_physiology(za_e, zf_s)
            y_phys_cf = x_phys_cf[:, trainer.phys_target_indices]
            r_cf = torch.clamp((y_phys_cf - mu_e_t) / torch.sqrt(var_e_t + 1e-4), -8.0, 8.0)
            za_cf, zf_cf = model.encode(xa_e_t, x_phys_cf, r_cf)

            out_orig_s = model.predict_from_latents(
                torch.from_numpy(z_act[sel_s]).float().to(trainer.device), zf_s
            )
            out_orig_e = model.predict_from_latents(
                za_e, torch.from_numpy(z_aff[sel_e]).float().to(trainer.device)
            )
            out_cf = model.predict_from_latents(za_cf, zf_cf)
            out_swap_direct = model.predict_from_latents(za_e, zf_s)

            delta_p_stress = torch.abs(out_cf["p_stress"] - out_orig_s["p_stress"]).cpu().numpy()
            delta_p_exert = torch.abs(out_cf["p_exertion"] - out_orig_e["p_exertion"]).cpu().numpy()
            cycle_mse = float(
                (torch.nn.functional.mse_loss(za_cf, za_e) + torch.nn.functional.mse_loss(zf_cf, zf_s)).item()
            )

            y_s_cf = ds_te.y_stress[sel_s]
            y_e_cf = ds_te.y_exertion[sel_e]
            y_joint_cf = (y_s_cf * y_e_cf).astype(np.int32)
            p_joint_cf = out_swap_direct["p_joint"].cpu().numpy()
            p_joint_cf_reenc = out_cf["p_joint"].cpu().numpy()

            cf_metrics = {
                "available": True,
                "is_real": False,
                "note": "Counterfactual latent-swapped combinations on unseen test subjects; NOT real dual-task ground truth.",
                "n_pairs": int(n_cf),
                "mean_abs_delta_p_stress_under_activity_swap": float(np.mean(delta_p_stress)),
                "mean_abs_delta_p_exertion_under_affect_swap": float(np.mean(delta_p_exert)),
                "latent_cycle_mse": cycle_mse,
                "cf_stress_auroc_after_swap": compute_binary_metrics(y_s_cf, out_cf["p_stress"].cpu().numpy())["auroc"],
                "cf_exertion_auroc_after_swap": compute_binary_metrics(y_e_cf, out_cf["p_exertion"].cpu().numpy())["auroc"],
                "cf_synthetic_joint_metrics": compute_binary_metrics(y_joint_cf, p_joint_cf),
                "cf_reencoded_joint_metrics": compute_binary_metrics(y_joint_cf, p_joint_cf_reenc),
            }

    return {
        "latent_disentanglement": {
            "loso_per_fold_nhsic_mean": loso_nhsic_ci.get("mean"),
            "loso_per_fold_nhsic_ci_low": loso_nhsic_ci.get("ci_low"),
            "loso_per_fold_nhsic_ci_high": loso_nhsic_ci.get("ci_high"),
            "test_oof_nhsic": heldout_nhsic,
            "probe_auroc_stress_from_z_affect": stress_from_aff,
            "probe_auroc_stress_from_z_activity": stress_from_act,
            "probe_auroc_exertion_from_z_activity": exert_from_act,
            "probe_auroc_exertion_from_z_affect": exert_from_aff,
            "probe_auroc_dataset_from_z_affect_rest": domain_from_aff_rest,
        },
        "counterfactual_consistency": cf_metrics,
        "_heldout_umap_bundle": {
            "dataset": ds_te,
            "z_activity": z_act,
            "z_affect": z_aff,
        },
    }


def run_activity_shift_and_cross_dataset(
    dataset: WindowedDataset,
    oof_preds: dict[str, dict[str, np.ndarray]],
    cfg: dict[str, Any],
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate activity-stratified performance, activity-shift extrapolation, and cross-dataset transfer."""
    seed = int(cfg["experiment"]["seed"])
    out: dict[str, Any] = {"activity_stratified": {}, "cross_dataset": {}, "activity_shift_extrapolation": {}}

    # 1. Activity-intensity stratified predictions across all OOF models
    # Define physical intensity bins from actual ACC_ENMO quantiles or ground-truth intensity
    enmo_idx = dataset.feature_names.index("acc_enmo_mean") if "acc_enmo_mean" in dataset.feature_names else 0
    enmo_vals = dataset.X_features[:, enmo_idx]
    q_low, q_high = np.quantile(enmo_vals, [0.33, 0.67])
    bins = {
        "low_sedentary": enmo_vals <= q_low,
        "moderate_activity": (enmo_vals > q_low) & (enmo_vals <= q_high),
        "high_vigorous": enmo_vals > q_high,
    }
    for m_name, preds in oof_preds.items():
        out["activity_stratified"][m_name] = {}
        for b_name, b_mask in bins.items():
            s_m = b_mask & (dataset.y_stress >= 0)
            e_m = b_mask & (dataset.y_exertion >= 0)
            dalia_ex = b_mask & (dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1)
            out["activity_stratified"][m_name][b_name] = {
                "n_windows": int(np.sum(b_mask)),
                "stress_auroc": compute_binary_metrics(dataset.y_stress[s_m], preds["p_stress"][s_m])["auroc"]
                if np.any(s_m) and len(np.unique(dataset.y_stress[s_m])) == 2
                else float("nan"),
                "exertion_auroc": compute_binary_metrics(dataset.y_exertion[e_m], preds["p_exertion"][e_m])["auroc"]
                if np.any(e_m) and len(np.unique(dataset.y_exertion[e_m])) == 2
                else float("nan"),
                "exercise_stress_fpr": float(np.mean(preds["p_stress"][dalia_ex] >= 0.5))
                if np.any(dalia_ex)
                else float("nan"),
            }

    # 2. Cross-dataset generalization:
    # (a) Train XGB & Disentangled strictly on WESAD -> evaluate false stress rates per PPG-DaLiA activity
    wesad_mask = (dataset.dataset_ids == "wesad") & dataset.is_real
    dalia_mask = (dataset.dataset_ids == "ppg_dalia") & dataset.is_real
    if np.any(wesad_mask) and np.any(dalia_mask):
        prep_w = prepare_fold_data(dataset, wesad_mask, dalia_mask, cfg=cfg, seed=seed, include_seq=False, device=device)
        xgb_w = ClassicalBaselineSuite("xgb", cfg, seed=seed)
        xgb_w.fit(
            prep_w.X_train,
            dataset.y_stress[wesad_mask],
            dataset.y_exertion[wesad_mask],
            dataset.y_intensity[wesad_mask],
            dataset.subject_ids[wesad_mask],
        )
        p_xgb_d = xgb_w.predict(prep_w.X_test)

        # Also check joint Disentangled model's false stress rates per PPG-DaLiA activity (from OOF!)
        per_activity = {}
        d_conds = dataset.condition_names[dalia_mask]
        for cond in sorted(set(str(c) for c in np.unique(d_conds))):
            cm = dalia_mask & (dataset.condition_names == cond)
            cm_in_d = d_conds == cond
            row = {
                "n_windows": int(np.sum(cm)),
                "wesad_only_xgb_stress_fpr": float(np.mean(p_xgb_d.p_stress[cm_in_d] >= 0.5)),
                "wesad_only_xgb_mean_p_stress": float(np.mean(p_xgb_d.p_stress[cm_in_d])),
            }
            for m_name, preds in oof_preds.items():
                row[f"oof_{m_name}_stress_fpr"] = float(np.mean(preds["p_stress"][cm] >= 0.5))
                row[f"oof_{m_name}_mean_p_stress"] = float(np.mean(preds["p_stress"][cm]))
            per_activity[cond] = row
        out["cross_dataset"]["wesad_to_dalia_per_activity"] = per_activity

        # (b) Train strictly on PPG-DaLiA -> evaluate false exertion rate on WESAD TSST vs Baseline
        prep_d = prepare_fold_data(dataset, dalia_mask, wesad_mask, cfg=cfg, seed=seed + 1, include_seq=False, device=device)
        xgb_d = ClassicalBaselineSuite("xgb", cfg, seed=seed + 1)
        xgb_d.fit(
            prep_d.X_train,
            dataset.y_stress[dalia_mask],
            dataset.y_exertion[dalia_mask],
            dataset.y_intensity[dalia_mask],
            dataset.subject_ids[dalia_mask],
        )
        p_xgb_w = xgb_d.predict(prep_d.X_test)
        w_conds = dataset.condition_names[wesad_mask]
        per_wesad = {}
        for cond in sorted(set(str(c) for c in np.unique(w_conds))):
            cm = wesad_mask & (dataset.condition_names == cond)
            cm_in_w = w_conds == cond
            row = {
                "n_windows": int(np.sum(cm)),
                "dalia_only_xgb_exertion_fpr": float(np.mean(p_xgb_w.p_exertion[cm_in_w] >= 0.5)),
                "dalia_only_xgb_mean_intensity": float(np.mean(p_xgb_w.exertion_intensity[cm_in_w])),
            }
            for m_name, preds in oof_preds.items():
                row[f"oof_{m_name}_exertion_fpr"] = float(np.mean(preds["p_exertion"][cm] >= 0.5))
            per_wesad[cond] = row
        out["cross_dataset"]["dalia_to_wesad_per_condition"] = per_wesad

    # 3. Activity-Shift Extrapolation: Train on sedentary/walking (exclude cycling & stairs AND held-out DaLiA subjects),
    # test strictly on held-out subjects' unseen vigorous activities (cycling & stairs) -> zero subject or activity leakage.
    vigorous_mask = np.isin(dataset.condition_names, ["cycling", "stairs"])
    dalia_subjs = sorted(set(str(s) for s in np.unique(dataset.subject_ids[dataset.dataset_ids == "ppg_dalia"])))
    if np.any(vigorous_mask) and len(dalia_subjs) >= 4:
        shift_holdout = set(dalia_subjs[-4:])
        tr_shift = (~vigorous_mask) & (~np.isin(dataset.subject_ids, list(shift_holdout))) & dataset.is_real
        te_shift = vigorous_mask & np.isin(dataset.subject_ids, list(shift_holdout)) & dataset.is_real
        prep_s = prepare_fold_data(dataset, tr_shift, te_shift, cfg=cfg, seed=seed + 7, include_seq=False, device=device)
        xgb_s = ClassicalBaselineSuite("xgb", cfg, seed=seed + 7)
        xgb_s.fit(
            prep_s.X_train,
            dataset.y_stress[tr_shift],
            dataset.y_exertion[tr_shift],
            dataset.y_intensity[tr_shift],
            dataset.subject_ids[tr_shift],
        )
        px = xgb_s.predict(prep_s.X_test)

        dom_arr = (dataset.dataset_ids == "ppg_dalia").astype(np.int64)
        dt = DisentangledTrainer(
            act_dim=prep_s.x_act_train.shape[1],
            phys_dim=prep_s.x_phys_train.shape[1],
            res_dim=prep_s.r_train.shape[1],
            phys_target_indices=prep_s.phys_target_in_xphys,
            cfg=cfg,
            device=device,
            seed=seed + 7,
        )
        dt.fit(
            prep_s.x_act_train,
            prep_s.x_phys_train,
            prep_s.r_train,
            prep_s.mu_train,
            prep_s.var_train,
            dataset.y_stress[tr_shift],
            dataset.y_exertion[tr_shift],
            dataset.y_intensity[tr_shift],
            dom_arr[tr_shift],
        )
        pd_res = dt.predict(prep_s.x_act_test, prep_s.x_phys_test, prep_s.r_test)

        out["activity_shift_extrapolation"] = {
            "n_heldout_vigorous_windows": int(np.sum(te_shift)),
            "xgb_vigorous_exertion_recall": float(np.mean(px.p_exertion >= 0.5)),
            "xgb_vigorous_stress_fpr": float(np.mean(px.p_stress >= 0.5)),
            "xgb_vigorous_intensity_rmse": compute_regression_metrics(dataset.y_intensity[te_shift], px.exertion_intensity)["rmse"],
            "disentangled_vigorous_exertion_recall": float(np.mean(pd_res["p_exertion"] >= 0.5)),
            "disentangled_vigorous_stress_fpr": float(np.mean(pd_res["p_stress"] >= 0.5)),
            "disentangled_vigorous_intensity_rmse": compute_regression_metrics(dataset.y_intensity[te_shift], pd_res["exertion_intensity"])["rmse"],
        }

    return out


def run_robustness_and_interpretability(
    dataset: WindowedDataset,
    fold0_artifacts: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run SNR noise degradation, missing-modality ablation, and SHAP feature importance."""
    seed = int(cfg["experiment"]["seed"])
    rng = np.random.default_rng(seed)
    res: dict[str, Any] = {"noise_robustness": [], "missing_modality": [], "shap": {}}

    dt: DisentangledTrainer | None = fold0_artifacts.get("disentangled_trainer")
    prep: FoldPreparedData | None = fold0_artifacts.get("fold0_prep")
    te_mask = fold0_artifacts.get("fold0_test_mask")
    xgb_model: ClassicalBaselineSuite | None = fold0_artifacts.get("xgb_model")
    dev = device or (dt.device if dt is not None else torch.device("cpu"))

    subjs = sorted(set(str(s) for s in np.unique(dataset.subject_ids)))
    # Hold out 3 WESAD + 3 PPG-DaLiA subjects cleanly for robustness & SHAP stability
    w_subjs = [s for s in subjs if s.startswith("wesad_")][:3]
    d_subjs = [s for s in subjs if s.startswith("dalia_")][:3]
    hold_subjs = set(w_subjs + d_subjs)
    if len(hold_subjs) >= 2:
        rob_te = np.isin(dataset.subject_ids, list(hold_subjs)) & dataset.is_real
        rob_tr = (~rob_te) & dataset.is_real
        prep_r = prepare_fold_data(dataset, rob_tr, rob_te, cfg=cfg, seed=seed + 99, include_seq=False, device=dev)
        dom_arr = (dataset.dataset_ids == "ppg_dalia").astype(np.int64)
        dt_r = DisentangledTrainer(
            act_dim=prep_r.x_act_train.shape[1],
            phys_dim=prep_r.x_phys_train.shape[1],
            res_dim=prep_r.r_train.shape[1],
            phys_target_indices=prep_r.phys_target_in_xphys,
            cfg=cfg,
            device=dev,
            seed=seed + 99,
        )
        dt_r.fit(
            prep_r.x_act_train,
            prep_r.x_phys_train,
            prep_r.r_train,
            prep_r.mu_train,
            prep_r.var_train,
            dataset.y_stress[rob_tr],
            dataset.y_exertion[rob_tr],
            dataset.y_intensity[rob_tr],
            dom_arr[rob_tr],
        )
        xgb_r = ClassicalBaselineSuite("xgb", cfg, seed=seed + 99)
        xgb_r.fit(
            prep_r.X_train,
            dataset.y_stress[rob_tr],
            dataset.y_exertion[rob_tr],
            dataset.y_intensity[rob_tr],
            dataset.subject_ids[rob_tr],
        )
    elif dt is not None and prep is not None and te_mask is not None:
        rob_te = te_mask
        prep_r = prep
        dt_r = dt
        xgb_r = xgb_model
    else:
        return res

    y_s = dataset.y_stress[rob_te]
    y_e = dataset.y_exertion[rob_te]
    ms = y_s >= 0
    me = y_e >= 0

    def _eval_perturbed(X_te_mod: np.ndarray, tag_dict: dict[str, Any]) -> dict[str, Any]:
        xa = X_te_mod[:, prep_r.act_indices]
        xp = X_te_mod[:, prep_r.phys_indices]
        _, _, phys_target_idx, _ = get_feature_split_indices(dataset)
        yp = X_te_mod[:, phys_target_idx]
        mu, var = prep_r.act_phys_model.predict(xa)
        r_mod, _ = compute_physiological_residuals(yp, mu, var)
        pd_out = dt_r.predict(xa, xp, r_mod)

        row = dict(tag_dict)
        row["disentangled_stress_auroc"] = (
            compute_binary_metrics(y_s[ms], pd_out["p_stress"][ms])["auroc"]
            if np.any(ms) and len(np.unique(y_s[ms])) == 2
            else float("nan")
        )
        row["disentangled_exertion_auroc"] = (
            compute_binary_metrics(y_e[me], pd_out["p_exertion"][me])["auroc"]
            if np.any(me) and len(np.unique(y_e[me])) == 2
            else float("nan")
        )
        if xgb_r is not None:
            px_out = xgb_r.predict(X_te_mod)
            row["xgb_stress_auroc"] = (
                compute_binary_metrics(y_s[ms], px_out.p_stress[ms])["auroc"]
                if np.any(ms) and len(np.unique(y_s[ms])) == 2
                else float("nan")
            )
            row["xgb_exertion_auroc"] = (
                compute_binary_metrics(y_e[me], px_out.p_exertion[me])["auroc"]
                if np.any(me) and len(np.unique(y_e[me])) == 2
                else float("nan")
            )
        return row

    # Clean baseline
    res["noise_robustness"].append(_eval_perturbed(prep_r.X_test, {"snr_db": 999.0}))
    for snr_db in cfg["evaluation"].get("noise_snrs_db", [30, 20, 15, 10, 5, 0]):
        noise_std = float(10.0 ** (-float(snr_db) / 20.0))
        X_noisy = prep_r.X_test + rng.normal(0.0, noise_std, size=prep_r.X_test.shape).astype(np.float32)
        res["noise_robustness"].append(_eval_perturbed(X_noisy, {"snr_db": float(snr_db)}))

    # Missing-modality ablation at test time
    res["missing_modality"].append(_eval_perturbed(prep_r.X_test, {"dropped_modality": "none"}))
    mod_map = {
        "bvp": dataset.feature_groups.get("bvp_hrv", []),
        "eda": dataset.feature_groups.get("eda", []),
        "temp": dataset.feature_groups.get("temp", []),
        "acc": dataset.feature_groups.get("activity", []),
    }
    for mod_name, idxs in mod_map.items():
        X_drop = prep_r.X_test.copy()
        if idxs:
            X_drop[:, idxs] = 0.0
        res["missing_modality"].append(_eval_perturbed(X_drop, {"dropped_modality": mod_name}))

    # SHAP interpretability on XGBoost & Disentangled model
    bg_n = min(60, len(prep_r.X_train))
    ev_n = min(120, len(prep_r.X_test))
    bg_idx = rng.choice(len(prep_r.X_train), size=bg_n, replace=False)
    ev_idx = rng.choice(len(prep_r.X_test), size=ev_n, replace=False)

    _, _, phys_target_idx, _ = get_feature_split_indices(dataset)
    def _disentangled_predict_stress(X_in: np.ndarray) -> np.ndarray:
        xa = X_in[:, prep_r.act_indices]
        xp = X_in[:, prep_r.phys_indices]
        yp = X_in[:, phys_target_idx]
        mu, var = prep_r.act_phys_model.predict(xa)
        r_m, _ = compute_physiological_residuals(yp, mu, var)
        return dt_r.predict(xa, xp, r_m)["p_stress"]

    def _disentangled_predict_exertion(X_in: np.ndarray) -> np.ndarray:
        xa = X_in[:, prep_r.act_indices]
        xp = X_in[:, prep_r.phys_indices]
        yp = X_in[:, phys_target_idx]
        mu, var = prep_r.act_phys_model.predict(xa)
        r_m, _ = compute_physiological_residuals(yp, mu, var)
        return dt_r.predict(xa, xp, r_m)["p_exertion"]

    exp_s = shap.KernelExplainer(_disentangled_predict_stress, prep_r.X_train[bg_idx])
    sv_s = exp_s.shap_values(prep_r.X_test[ev_idx], nsamples=80, silent=True)
    exp_e = shap.KernelExplainer(_disentangled_predict_exertion, prep_r.X_train[bg_idx])
    sv_e = exp_e.shap_values(prep_r.X_test[ev_idx], nsamples=80, silent=True)

    mean_abs_s = np.mean(np.abs(np.asarray(sv_s)), axis=0)
    mean_abs_e = np.mean(np.abs(np.asarray(sv_e)), axis=0)
    res["shap"] = {
        "feature_names": dataset.feature_names,
        "disentangled_stress_mean_abs_shap": mean_abs_s.tolist(),
        "disentangled_exertion_mean_abs_shap": mean_abs_e.tolist(),
    }
    if xgb_r is not None and xgb_r.stress_clf is not None:
        try:
            tx_s = shap.TreeExplainer(xgb_r.stress_clf)
            tsv_s = tx_s.shap_values(prep_r.X_test[ev_idx])
            if isinstance(tsv_s, list):
                tsv_s = tsv_s[1]
            res["shap"]["xgb_stress_mean_abs_shap"] = np.mean(np.abs(tsv_s), axis=0).tolist()
        except Exception:
            pass

    return res


def run_causal_signature_analysis(
    dataset: WindowedDataset,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run PCMCI and Transfer Entropy causal discovery across condition trajectories."""
    c_cfg = cfg["causal"]
    causal_vars = [
        "acc_dyn_rms",
        "bvp_hr_mean",
        "bvp_rmssd_ms",
        "eda_phasic_mean",
        "eda_scr_rate_per_min",
        "temp_slope_c_per_min",
    ]
    avail_vars = [v for v in causal_vars if v in dataset.feature_names]
    var_idx = [dataset.feature_names.index(v) for v in avail_vars]

    target_conditions = [
        ("wesad", "baseline"),
        ("wesad", "stress"),
        ("wesad", "meditation"),
        ("ppg_dalia", "sitting"),
        ("ppg_dalia", "walking"),
        ("ppg_dalia", "cycling"),
        ("ppg_dalia", "stairs"),
    ]

    results: dict[str, Any] = {"variables": avail_vars, "conditions": {}}
    for ds_name, cond_name in target_conditions:
        cm = (dataset.dataset_ids == ds_name) & (dataset.condition_names == cond_name) & dataset.is_real
        if np.sum(cm) < 25:
            continue
        series_list: list[np.ndarray] = []
        for sid in sorted(set(str(s) for s in np.unique(dataset.subject_ids[cm]))):
            sm = cm & (dataset.subject_ids == sid)
            order = np.argsort(dataset.window_start_sec[sm])
            t_starts = dataset.window_start_sec[sm][order]
            vals = dataset.X_features[sm][order][:, var_idx]
            # Split into contiguous 5s-stride segments so causal lags never cross gaps
            breaks = np.where(np.diff(t_starts) > 10.5)[0] + 1
            for seg in np.split(vals, breaks):
                if len(seg) >= 12:
                    series_list.append(seg)

        if not series_list:
            continue
        edges = run_pcmci_panel(
            series_list,
            avail_vars,
            max_lag=int(c_cfg.get("max_lag", 6)),
            alpha_pc1=float(c_cfg.get("alpha_pc1", 0.10)),
            alpha_fdr=float(c_cfg.get("alpha_fdr", 0.05)),
        )
        te_mat, te_p = compute_transfer_entropy_matrix(
            series_list,
            avail_vars,
            lag=1,
            n_surrogates=int(c_cfg.get("te_n_surrogates", 100)),
            seed=int(cfg["experiment"]["seed"]),
        )
        sig_edges = [
            {
                "source": e.source,
                "target": e.target,
                "lag": e.lag,
                "lag_sec": e.lag * float(cfg["windowing"].get("stride_sec", 5.0)),
                "mci_r": e.statistic,
                "p_value": e.p_value,
                "q_value": e.q_value,
            }
            for e in edges
            if e.significant
        ]
        all_edges = [
            {
                "source": e.source,
                "target": e.target,
                "lag": e.lag,
                "mci_r": e.statistic,
                "p_value": e.p_value,
                "q_value": e.q_value,
                "significant": e.significant,
            }
            for e in edges
        ]
        results["conditions"][f"{ds_name}_{cond_name}"] = {
            "n_segments": len(series_list),
            "n_points": int(sum(len(s) for s in series_list)),
            "significant_edges": sig_edges,
            "all_edges": all_edges,
            "te_matrix": te_mat.tolist(),
            "te_p_matrix": te_p.tolist(),
        }

    return results
