"""Journal Upgrade Evaluations: Confound Audit, Identifiability-Aware Abstention, and Residual Ablation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from xgboost import XGBClassifier

from ..data.schema import WindowedDataset
from ..models.classical_baselines import ClassicalBaselineSuite
from ..models.disentangled_model import DisentangledTrainer
from ..models.shortcut_baselines import ShortcutAuditModel
from .experiments import prepare_fold_data
from .metrics import (
    bootstrap_subject_ci,
    compute_binary_metrics,
    paired_wilcoxon_holm,
)
from .splits import iter_loso_splits


def _collect_subject_metric_vectors(
    dataset: WindowedDataset,
    p_stress: np.ndarray,
    p_exertion: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> dict[str, list[float]]:
    """Compute per-subject distributions for macro_f1, balanced_accuracy, auroc, ece, ex_stress_fpr."""
    use_m = np.ones(len(dataset.y_stress), dtype=bool) if valid_mask is None else valid_mask
    s_mask = (dataset.y_stress >= 0) & use_m
    e_mask = (dataset.y_exertion >= 0) & use_m

    vecs: dict[str, list[float]] = {
        "stress_macro_f1": [],
        "stress_balanced_accuracy": [],
        "stress_auroc": [],
        "stress_ece": [],
        "exertion_macro_f1": [],
        "exertion_balanced_accuracy": [],
        "exertion_auroc": [],
        "exertion_ece": [],
        "ex_stress_fpr": [],
    }

    for sid in sorted(set(str(s) for s in np.unique(dataset.subject_ids))):
        sm = dataset.subject_ids == sid
        sm_s = sm & s_mask
        if np.any(sm_s) and len(np.unique(dataset.y_stress[sm_s])) == 2:
            m = compute_binary_metrics(dataset.y_stress[sm_s], p_stress[sm_s])
            vecs["stress_macro_f1"].append(m["macro_f1"])
            vecs["stress_balanced_accuracy"].append(m["balanced_accuracy"])
            vecs["stress_auroc"].append(m["auroc"])
            vecs["stress_ece"].append(m["ece"])

        if p_exertion is not None:
            sm_e = sm & e_mask
            if np.any(sm_e) and len(np.unique(dataset.y_exertion[sm_e])) == 2:
                me = compute_binary_metrics(dataset.y_exertion[sm_e], p_exertion[sm_e])
                vecs["exertion_macro_f1"].append(me["macro_f1"])
                vecs["exertion_balanced_accuracy"].append(me["balanced_accuracy"])
                vecs["exertion_auroc"].append(me["auroc"])
                vecs["exertion_ece"].append(me["ece"])

        dalia_ex = sm & use_m & (dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1)
        if np.any(dalia_ex):
            vecs["ex_stress_fpr"].append(float(np.mean(p_stress[dalia_ex] >= 0.5)))

    return vecs


def _summarize_with_stats(
    dataset: WindowedDataset,
    p_stress: np.ndarray,
    p_exertion: np.ndarray | None,
    cfg: dict[str, Any],
    valid_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    seed = int(cfg["experiment"]["seed"])
    n_boot = int(cfg["evaluation"].get("n_bootstrap", 1000))
    ci_lvl = float(cfg["evaluation"].get("ci_level", 0.95))

    use_m = np.ones(len(dataset.y_stress), dtype=bool) if valid_mask is None else valid_mask
    s_mask = (dataset.y_stress >= 0) & use_m
    e_mask = (dataset.y_exertion >= 0) & use_m
    dalia_ex = use_m & (dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1)

    pooled_s = compute_binary_metrics(dataset.y_stress[s_mask], p_stress[s_mask]) if np.any(s_mask) else {}
    pooled_e = (
        compute_binary_metrics(dataset.y_exertion[e_mask], p_exertion[e_mask])
        if (p_exertion is not None and np.any(e_mask))
        else {}
    )
    pooled_fpr = float(np.mean(p_stress[dalia_ex] >= 0.5)) if np.any(dalia_ex) else float("nan")

    vecs = _collect_subject_metric_vectors(dataset, p_stress, p_exertion, valid_mask=valid_mask)
    stats_out = {
        "pooled_stress": pooled_s,
        "pooled_exertion": pooled_e,
        "pooled_ex_stress_fpr": pooled_fpr,
        "subject_stats": {
            k: bootstrap_subject_ci(v, n_bootstrap=n_boot, ci_level=ci_lvl, seed=seed)
            for k, v in vecs.items()
        },
    }
    return stats_out, vecs


def run_confound_audit_and_residual_ablation(
    dataset: WindowedDataset,
    cfg: dict[str, Any],
    oof_npz: Any | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Execute Upgrade 1 (Confound Audit), Upgrade 2 (Identifiability OOF), and Upgrade 3 (Residuals)."""
    seed = int(cfg["experiment"]["seed"])
    n = len(dataset.y_stress)
    folds = list(iter_loso_splits(dataset.subject_ids, dataset.dataset_ids, is_real=dataset.is_real))
    domain_arr = (dataset.dataset_ids == "ppg_dalia").astype(np.int64)
    act_idx_raw = sorted(dataset.feature_groups.get("activity", []))

    shortcut_names = [
        "shortcut_protocol_position",
        "shortcut_dataset_id",
        "shortcut_acc_only",
        "shortcut_subject_id",
        "shortcut_all_confounds",
    ]
    model_names = shortcut_names + [
        "xgb_no_residual",
        "xgb_plus_residual",
        "disentangled_no_residual",
        "disentangled_identifiable",
    ]

    oof: dict[str, dict[str, np.ndarray]] = {
        m: {
            "p_stress": np.zeros(n, dtype=np.float32),
            "p_exertion": np.zeros(n, dtype=np.float32),
        }
        for m in model_names
    }
    oof["disentangled_identifiable"]["exertion_intensity"] = np.zeros(n, dtype=np.float32)
    oof["disentangled_identifiable"]["detectability"] = np.zeros(n, dtype=np.float32)
    oof["disentangled_identifiable"]["exertion_masking_factor"] = np.zeros(n, dtype=np.float32)
    oof["disentangled_identifiable"]["mean_sigma_phys"] = np.zeros(n, dtype=np.float32)
    oof["disentangled_identifiable"]["tau_q15_train"] = np.zeros(n, dtype=np.float32)

    for fold in folds:
        print(f"  [Upgrades LOSO] Fold {fold.fold_idx + 1}/{len(folds)} ({fold.test_subject})", flush=True)
        tr, te = fold.train_mask, fold.test_mask
        f_seed = seed + fold.fold_idx

        prep = prepare_fold_data(dataset, tr, te, cfg=cfg, seed=f_seed, include_seq=False, device=device)

        # 1. Shortcut baselines (strictly fit on training fold)
        for s_name in shortcut_names:
            s_type = s_name.replace("shortcut_", "")
            sc = ShortcutAuditModel(shortcut_type=s_type, seed=f_seed)
            sc.fit(
                prep.x_act_train,
                dataset.window_start_sec[tr],
                dataset.dataset_ids[tr],
                dataset.subject_ids[tr],
                dataset.y_stress[tr],
                dataset.y_exertion[tr],
            )
            sp = sc.predict(
                prep.x_act_test,
                dataset.window_start_sec[te],
                dataset.dataset_ids[te],
                dataset.subject_ids[te],
            )
            oof[s_name]["p_stress"][te] = sp.p_stress
            oof[s_name]["p_exertion"][te] = sp.p_exertion

        # 2. Upgrade 3 (Scikit-learn / XGBoost): without vs with standardized physiological residuals
        if oof_npz is not None and "xgb__p_stress" in oof_npz.files:
            oof["xgb_no_residual"]["p_stress"][te] = oof_npz["xgb__p_stress"][te]
            oof["xgb_no_residual"]["p_exertion"][te] = oof_npz["xgb__p_exertion"][te]
        else:
            xgb_base = ClassicalBaselineSuite("xgb", cfg, seed=f_seed)
            xgb_base.fit(
                prep.X_train,
                dataset.y_stress[tr],
                dataset.y_exertion[tr],
                dataset.y_intensity[tr],
                dataset.subject_ids[tr],
            )
            pb = xgb_base.predict(prep.X_test)
            oof["xgb_no_residual"]["p_stress"][te] = pb.p_stress
            oof["xgb_no_residual"]["p_exertion"][te] = pb.p_exertion

        # Append standardized residuals + summary indices as extra stress features for XGBoost
        X_tr_res = np.hstack(
            [
                prep.X_train,
                prep.r_train,
                prep.res_summary_train["residual_l2_excess"][:, None],
                prep.res_summary_train.get("residual_autonomic_index", np.zeros(len(prep.X_train)))[:, None],
            ]
        ).astype(np.float32)
        X_te_res = np.hstack(
            [
                prep.X_test,
                prep.r_test,
                prep.res_summary_test["residual_l2_excess"][:, None],
                prep.res_summary_test.get("residual_autonomic_index", np.zeros(len(prep.X_test)))[:, None],
            ]
        ).astype(np.float32)
        xgb_res = ClassicalBaselineSuite("xgb", cfg, seed=f_seed)
        xgb_res.fit(
            X_tr_res,
            dataset.y_stress[tr],
            dataset.y_exertion[tr],
            dataset.y_intensity[tr],
            dataset.subject_ids[tr],
        )
        pr = xgb_res.predict(X_te_res)
        oof["xgb_plus_residual"]["p_stress"][te] = pr.p_stress
        oof["xgb_plus_residual"]["p_exertion"][te] = pr.p_exertion

        # 3. Upgrade 2 & 3 (PyTorch Disentangled): No-Residual vs Identifiable+Residual
        dt_no_res = DisentangledTrainer(
            act_dim=prep.x_act_train.shape[1],
            phys_dim=prep.x_phys_train.shape[1],
            res_dim=prep.r_train.shape[1],
            phys_target_indices=prep.phys_target_in_xphys,
            cfg=cfg,
            override_params={"use_residuals": False},
            device=device,
            seed=f_seed,
        )
        dt_no_res.fit(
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
        p_dnr = dt_no_res.predict(prep.x_act_test, prep.x_phys_test, prep.r_test, var_phys=prep.var_test)
        oof["disentangled_no_residual"]["p_stress"][te] = p_dnr["p_stress"]
        oof["disentangled_no_residual"]["p_exertion"][te] = p_dnr["p_exertion"]

        dt_id = DisentangledTrainer(
            act_dim=prep.x_act_train.shape[1],
            phys_dim=prep.x_phys_train.shape[1],
            res_dim=prep.r_train.shape[1],
            phys_target_indices=prep.phys_target_in_xphys,
            cfg=cfg,
            override_params={"use_residuals": True},
            device=device,
            seed=f_seed,
        )
        dt_id.fit(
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
        # Calibrate abstention quantile threshold strictly on training stress windows
        p_tr_id = dt_id.predict(prep.x_act_train, prep.x_phys_train, prep.r_train, var_phys=prep.var_train)
        s_tr_m = dataset.y_stress[tr] >= 0
        tau_q15 = float(np.quantile(p_tr_id["detectability"][s_tr_m], 0.15)) if np.any(s_tr_m) else 0.50

        p_te_id = dt_id.predict(prep.x_act_test, prep.x_phys_test, prep.r_test, var_phys=prep.var_test)
        oof["disentangled_identifiable"]["p_stress"][te] = p_te_id["p_stress"]
        oof["disentangled_identifiable"]["p_exertion"][te] = p_te_id["p_exertion"]
        oof["disentangled_identifiable"]["exertion_intensity"][te] = p_te_id["exertion_intensity"]
        oof["disentangled_identifiable"]["detectability"][te] = p_te_id["detectability"]
        oof["disentangled_identifiable"]["exertion_masking_factor"][te] = p_te_id["exertion_masking_factor"]
        oof["disentangled_identifiable"]["mean_sigma_phys"][te] = np.sqrt(np.mean(prep.var_test, axis=1) + 1e-4)
        oof["disentangled_identifiable"]["tau_q15_train"][te] = tau_q15

    # Summarize all models with mean +- SD, 95% CI, and Holm-corrected Wilcoxon tests
    summaries: dict[str, Any] = {}
    subj_vecs: dict[str, dict[str, list[float]]] = {}
    for m in model_names:
        summaries[m], subj_vecs[m] = _summarize_with_stats(
            dataset, oof[m]["p_stress"], oof[m]["p_exertion"], cfg
        )

    # Upgrade 1 Holm-Wilcoxon comparisons: Disentangled-Identifiable vs all shortcuts & XGB
    audit_baselines = shortcut_names + ["xgb_no_residual"]
    ref_v = subj_vecs["disentangled_identifiable"]
    confound_tests = {}
    for metric_key in ["stress_macro_f1", "stress_balanced_accuracy", "stress_auroc", "stress_ece", "exertion_auroc", "ex_stress_fpr"]:
        comp_dict = {b: np.asarray(subj_vecs[b][metric_key]) for b in audit_baselines}
        confound_tests[metric_key] = paired_wilcoxon_holm(np.asarray(ref_v[metric_key]), comp_dict)

    # Upgrade 3 Holm-Wilcoxon comparisons: (+Residual vs No-Residual) across XGB & Disentangled
    res_tests = {}
    for metric_key in ["stress_macro_f1", "stress_balanced_accuracy", "stress_auroc", "stress_ece", "ex_stress_fpr"]:
        xgb_res_t = paired_wilcoxon_holm(
            np.asarray(subj_vecs["xgb_plus_residual"][metric_key]),
            {"xgb_no_residual": np.asarray(subj_vecs["xgb_no_residual"][metric_key])},
        )["xgb_no_residual"]
        dis_res_t = paired_wilcoxon_holm(
            np.asarray(subj_vecs["disentangled_identifiable"][metric_key]),
            {"disentangled_no_residual": np.asarray(subj_vecs["disentangled_no_residual"][metric_key])},
        )["disentangled_no_residual"]
        # Holm correction across the 2 model-family residual comparisons per metric
        from .metrics import holm_bonferroni_correction
        p_adj = holm_bonferroni_correction([xgb_res_t["wilcoxon_p"], dis_res_t["wilcoxon_p"]])
        xgb_res_t["wilcoxon_p_holm"] = p_adj[0]
        dis_res_t["wilcoxon_p_holm"] = p_adj[1]
        res_tests[metric_key] = {
            "xgb_plus_vs_no_residual": xgb_res_t,
            "disentangled_plus_vs_no_residual": dis_res_t,
        }

    return {
        "oof": oof,
        "summaries": summaries,
        "subj_vecs": subj_vecs,
        "confound_holm_tests": confound_tests,
        "residual_holm_tests": res_tests,
    }


def evaluate_identifiability_and_abstention(
    dataset: WindowedDataset,
    oof_id: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute Upgrade 2 curves (Detectability vs Intensity, Risk-Coverage) and Abstention metrics."""
    seed = int(cfg["experiment"]["seed"])
    n_boot = int(cfg["evaluation"].get("n_bootstrap", 1000))
    ci_lvl = float(cfg["evaluation"].get("ci_level", 0.95))

    p_s = oof_id["p_stress"]
    p_e = oof_id["p_exertion"]
    intens = oof_id["exertion_intensity"]
    det = oof_id["detectability"]
    tau_q15 = oof_id["tau_q15_train"]

    # 1. Stress-Detectability-vs-Exertion-Intensity Curve (by predicted intensity bins & true activity)
    bins = [
        ("0.00-0.10 (Rest/Sedentary)", (intens >= 0.0) & (intens < 0.10)),
        ("0.10-0.30 (Light)", (intens >= 0.10) & (intens < 0.30)),
        ("0.30-0.60 (Moderate)", (intens >= 0.30) & (intens < 0.60)),
        ("0.60-1.00 (Vigorous)", (intens >= 0.60) & (intens <= 1.01)),
    ]
    det_vs_intensity_bins = []
    for label, bmask in bins:
        if not np.any(bmask):
            continue
        subj_means = [
            float(np.mean(det[bmask & (dataset.subject_ids == sid)]))
            for sid in np.unique(dataset.subject_ids[bmask])
        ]
        ci = bootstrap_subject_ci(subj_means, n_bootstrap=n_boot, ci_level=ci_lvl, seed=seed)
        dalia_ex = bmask & (dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1)
        det_vs_intensity_bins.append(
            {
                "bin": label,
                "n_windows": int(np.sum(bmask)),
                "mean_intensity": float(np.mean(intens[bmask])),
                "detectability_pooled_mean": float(np.mean(det[bmask])),
                "detectability_subj_mean": ci["mean"],
                "detectability_subj_sd": ci["std"],
                "detectability_ci_low": ci["ci_low"],
                "detectability_ci_high": ci["ci_high"],
                "exercise_stress_fpr_in_bin": float(np.mean(p_s[dalia_ex] >= 0.5)) if np.any(dalia_ex) else float("nan"),
            }
        )

    # Also compute detectability per real condition (WESAD & PPG-DaLiA)
    per_condition_det = []
    for ds_id, cond in [
        ("wesad", "baseline"),
        ("wesad", "stress"),
        ("wesad", "meditation"),
        ("ppg_dalia", "sitting"),
        ("ppg_dalia", "working"),
        ("ppg_dalia", "driving"),
        ("ppg_dalia", "walking"),
        ("ppg_dalia", "stairs"),
        ("ppg_dalia", "cycling"),
    ]:
        cm = (dataset.dataset_ids == ds_id) & (dataset.condition_names == cond)
        if not np.any(cm):
            continue
        sm = [float(np.mean(det[cm & (dataset.subject_ids == s)])) for s in np.unique(dataset.subject_ids[cm])]
        ci = bootstrap_subject_ci(sm, n_bootstrap=n_boot, ci_level=ci_lvl, seed=seed)
        per_condition_det.append(
            {
                "condition": f"{ds_id}:{cond}",
                "n_windows": int(np.sum(cm)),
                "mean_pred_intensity": float(np.mean(intens[cm])),
                "detectability_subj_mean": ci["mean"],
                "detectability_subj_sd": ci["std"],
                "detectability_ci_low": ci["ci_low"],
                "detectability_ci_high": ci["ci_high"],
            }
        )

    # 2. Risk-Coverage Curve (comparing Detectability ordering vs Naive Max-Prob Confidence |2p - 1|)
    # Evaluate joint risk across BOTH WESAD Stress windows (classification error) AND DaLiA Exertion windows (false stress alarm)
    eval_joint_mask = (dataset.y_stress >= 0) | ((dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1))
    y_joint_stress_target = np.where(dataset.y_stress >= 0, dataset.y_stress, 0)  # DaLiA exercise has true stress alarm = 0
    err_indicator = ((p_s >= 0.5).astype(int) != y_joint_stress_target).astype(np.float64)

    s_only_mask = dataset.y_stress >= 0
    dalia_ex_mask = (dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1)

    cov_grid = [1.0, 0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30]
    naive_conf = np.abs(2.0 * p_s - 1.0)

    def _compute_rc(score_arr: np.ndarray) -> tuple[list[dict[str, float]], float]:
        rows = []
        idx_eval = np.where(eval_joint_mask)[0]
        order = idx_eval[np.argsort(-score_arr[idx_eval])]
        for cov in cov_grid:
            k = max(20, int(round(cov * len(order))))
            sel = order[:k]
            sel_bool = np.zeros(len(p_s), dtype=bool)
            sel_bool[sel] = True

            joint_risk = float(np.mean(err_indicator[sel]))
            ws = sel_bool & s_only_mask
            de = sel_bool & dalia_ex_mask
            wesad_err = float(np.mean((p_s[ws] >= 0.5) != dataset.y_stress[ws])) if np.any(ws) else float("nan")
            wesad_macro_f1 = (
                compute_binary_metrics(dataset.y_stress[ws], p_s[ws])["macro_f1"]
                if (np.any(ws) and len(np.unique(dataset.y_stress[ws])) == 2)
                else float("nan")
            )
            ex_fpr = float(np.mean(p_s[de] >= 0.5)) if np.any(de) else 0.0
            rows.append(
                {
                    "coverage": float(cov),
                    "n_accepted": int(k),
                    "joint_risk": joint_risk,
                    "wesad_error": wesad_err,
                    "wesad_macro_f1": wesad_macro_f1,
                    "exercise_stress_fpr": ex_fpr,
                    "exertion_kept_frac": float(np.sum(de) / max(np.sum(dalia_ex_mask), 1)),
                }
            )
        covs = np.array([r["coverage"] for r in rows][::-1])
        risks = np.array([r["joint_risk"] for r in rows][::-1])
        aurc = float(np.trapezoid(risks, covs) / max(covs[-1] - covs[0], 1e-6))
        return rows, aurc

    rc_detectability, aurc_det = _compute_rc(det)
    rc_naive, aurc_naive = _compute_rc(naive_conf)

    # 3. Abstention Operating Points (No Abstention vs tau_q15 vs tau=0.50 vs tau=0.60)
    operating_points: dict[str, Any] = {}
    op_vecs: dict[str, dict[str, list[float]]] = {}
    policies = [
        ("no_abstention", np.ones(len(p_s), dtype=bool)),
        ("abstain_tau_q15_train", det >= tau_q15),
        ("abstain_tau_0.50", det >= 0.50),
        ("abstain_tau_0.60", det >= 0.60),
    ]
    for pname, acc_mask in policies:
        stats_p, vecs_p = _summarize_with_stats(dataset, p_s, p_e, cfg, valid_mask=acc_mask)
        wesad_cov = float(np.mean(acc_mask[s_only_mask])) if np.any(s_only_mask) else float("nan")
        ex_cov = float(np.mean(acc_mask[dalia_ex_mask])) if np.any(dalia_ex_mask) else float("nan")
        overall_cov = float(np.mean(acc_mask[eval_joint_mask]))
        # Effective unconditional exercise-stress alarm rate (abstained windows do NOT fire stress alarms)
        uncond_ex_fpr = float(np.mean((p_s[dalia_ex_mask] >= 0.5) & acc_mask[dalia_ex_mask]))
        stats_p["coverage_overall"] = overall_cov
        stats_p["coverage_wesad_stress_eval"] = wesad_cov
        stats_p["coverage_dalia_exercise"] = ex_cov
        stats_p["unconditional_ex_stress_fpr_with_abstention"] = uncond_ex_fpr
        operating_points[pname] = stats_p
        op_vecs[pname] = vecs_p

    # Paired Wilcoxon + Holm tests comparing abstention policies vs no_abstention on accepted WESAD stress
    abst_holm = {}
    for metric_key in ["stress_macro_f1", "stress_balanced_accuracy", "stress_auroc", "stress_ece"]:
        comps = {
            p: np.asarray(op_vecs[p][metric_key])
            for p in ("abstain_tau_q15_train", "abstain_tau_0.50", "abstain_tau_0.60")
            if len(op_vecs[p][metric_key]) == len(op_vecs["no_abstention"][metric_key])
        }
        if comps:
            abst_holm[metric_key] = paired_wilcoxon_holm(np.asarray(op_vecs["no_abstention"][metric_key]), comps)

    return {
        "detectability_vs_intensity_bins": det_vs_intensity_bins,
        "detectability_per_condition": per_condition_det,
        "risk_coverage_detectability": rc_detectability,
        "risk_coverage_naive_confidence": rc_naive,
        "aurc_detectability": aurc_det,
        "aurc_naive_confidence": aurc_naive,
        "abstention_operating_points": operating_points,
        "abstention_holm_tests": abst_holm,
    }
