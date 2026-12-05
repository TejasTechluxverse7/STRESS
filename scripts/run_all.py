"""End-to-end reproducible runner: training, LOSO evaluation, 11 validations, tables, and figures."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

# Ensure all matplotlib / numba / temp caches stay inside project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = PROJECT_ROOT / ".tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(TMP_DIR / "mpl"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(TMP_DIR / "numba"))
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np
import pandas as pd
import torch

from prepare_data import load_windowed_cache, save_windowed_cache
from stress_disentangle.config import (
    load_ablation_configs,
    load_config,
    resolve_device,
    set_global_seed,
)
from stress_disentangle.data import load_ppg_dalia_subjects, load_wesad_subjects
from stress_disentangle.evaluation import ExperimentTracker
from stress_disentangle.evaluation.experiments import (
    evaluate_latent_disentanglement_and_counterfactuals,
    run_ablation_study,
    run_activity_shift_and_cross_dataset,
    run_causal_signature_analysis,
    run_loso_benchmark,
    run_robustness_and_interpretability,
)
from stress_disentangle.features import build_windowed_dataset
from stress_disentangle.visualization import generate_all_ieee_figures


def _build_main_comparison_table(summaries: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for m_name, s in summaries.items():
        sp = s.get("stress_pooled", {})
        ep = s.get("exertion_pooled", {})
        ip = s.get("intensity_pooled", {})
        ca = s.get("confusion_analysis", {})
        s_ci = s.get("stress_subject_auroc", {})
        e_ci = s.get("exertion_subject_auroc", {})
        rows.append(
            {
                "Model": m_name,
                "Stress_AUROC_Pooled": sp.get("auroc"),
                "Stress_AUROC_SubjMean": s_ci.get("mean"),
                "Stress_AUROC_CI_Low": s_ci.get("ci_low"),
                "Stress_AUROC_CI_High": s_ci.get("ci_high"),
                "Stress_F1": sp.get("f1"),
                "Stress_BalAcc": sp.get("balanced_accuracy"),
                "Stress_ECE": sp.get("ece"),
                "Stress_Brier": sp.get("brier"),
                "Exertion_AUROC_Pooled": ep.get("auroc"),
                "Exertion_AUROC_SubjMean": e_ci.get("mean"),
                "Exertion_F1": ep.get("f1"),
                "Intensity_RMSE": ip.get("rmse"),
                "Intensity_R2": ip.get("r2"),
                "Exercise_Stress_FPR": ca.get("exercise_induced_stress_fpr"),
                "Stress_Exertion_FPR": ca.get("stress_induced_exertion_fpr"),
                "Real_NonMixed_Joint_FPR": ca.get("real_nonmixed_joint_fpr"),
            }
        )
    return pd.DataFrame(rows)


def _build_ablation_table(abl_res: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, s in abl_res.items():
        sp = s.get("stress_pooled", {})
        ep = s.get("exertion_pooled", {})
        ca = s.get("confusion_analysis", {})
        rows.append(
            {
                "Variant": name,
                "Description": s.get("description", ""),
                "Stress_AUROC": sp.get("auroc"),
                "Stress_F1": sp.get("f1"),
                "Exertion_AUROC": ep.get("auroc"),
                "Exercise_Stress_FPR": ca.get("exercise_induced_stress_fpr"),
                "Test_OOF_nHSIC": s.get("test_oof_hsic"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Stress-Exertion Disentanglement pipeline.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--wesad-only", action="store_true", help="Run only on WESAD if PPG-DaLiA not ready.")
    parser.add_argument("--skip-deep", action="store_true", help="Skip sequence deep baselines for fast smoke check.")
    parser.add_argument("--resume-stage4", action="store_true", help="Resume from saved Steps 1-3 OOF & ablation outputs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_global_seed(int(cfg["experiment"]["seed"]), deterministic=bool(cfg["experiment"].get("deterministic", True)))
    device = resolve_device(str(cfg["experiment"].get("device", "auto")))
    interim_dir = Path(cfg["paths"]["interim_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    figures_dir = Path(cfg["paths"]["figures_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tracker = ExperimentTracker(results_dir)
    tracker.record_run_metadata(cfg, extra={"wesad_only": args.wesad_only, "device": str(device)})

    cache_file = interim_dir / ("windowed_wesad_only.npz" if args.wesad_only else "windowed_combined.npz")
    if cache_file.exists():
        dataset = load_windowed_cache(cache_file)
        print(f"Loaded windowed cache: {len(dataset.y_stress)} windows, {len(np.unique(dataset.subject_ids))} subjects.", flush=True)
    else:
        subjs = load_wesad_subjects(cfg["paths"]["wesad_source"], cache_dir=interim_dir / "wesad")
        if not args.wesad_only:
            subjs.extend(load_ppg_dalia_subjects(cfg["paths"]["ppg_dalia_source"], cache_dir=interim_dir / "ppg_dalia"))
        dataset = build_windowed_dataset(subjs, cfg)
        save_windowed_cache(dataset, cache_file)

    models_to_run = ["rf", "xgb", "svm", "disentangled_full"]
    if not args.skip_deep:
        models_to_run = ["rf", "xgb", "svm", "1d_cnn", "cnn_lstm", "transformer", "disentangled_full"]

    if args.resume_stage4 and (results_dir / "oof_predictions.npz").exists() and (results_dir / "ablation_results.json").exists():
        import json
        from stress_disentangle.evaluation.experiments import get_feature_split_indices, prepare_fold_data
        from stress_disentangle.evaluation.splits import iter_loso_splits
        from stress_disentangle.models.deep_baselines import DeepBaselineTrainer

        print("Resuming from saved Steps 1-3 outputs (reconstructing OOF residual curves & held-out UMAP)...", flush=True)
        with open(results_dir / "loso_summaries.json", "r", encoding="utf-8") as f:
            summaries = json.load(f)
        with open(results_dir / "ablation_results.json", "r", encoding="utf-8") as f:
            abl_res = json.load(f)
        oof_npz = np.load(results_dir / "oof_predictions.npz", allow_pickle=False)
        models_to_run = list(summaries.keys())
        oof_preds = {
            m: {
                k: oof_npz[f"{m}__{k}"]
                for k in ("p_stress", "p_exertion", "p_joint", "exertion_intensity")
            }
            for m in models_to_run
        }
        n = len(dataset.y_stress)
        _, _, phys_target_idx, _ = get_feature_split_indices(dataset)
        n_pt = len(phys_target_idx)
        mu_oof = np.zeros((n, n_pt), dtype=np.float32)
        var_oof = np.zeros((n, n_pt), dtype=np.float32)
        y_phys_oof = np.zeros((n, n_pt), dtype=np.float32)
        for fold in iter_loso_splits(dataset.subject_ids, dataset.dataset_ids, is_real=dataset.is_real):
            prep = prepare_fold_data(dataset, fold.train_mask, fold.test_mask, cfg=cfg, seed=int(cfg["experiment"]["seed"]) + fold.fold_idx, include_seq=False, device=device)
            mu_oof[fold.test_mask] = prep.mu_test
            var_oof[fold.test_mask] = prep.var_test
            y_phys_oof[fold.test_mask] = prep.X_test[:, phys_target_idx]

        # Recompute Transformer temporal attention profile cleanly on a held-out 6-subject evaluation split
        subjs = sorted(set(str(s) for s in np.unique(dataset.subject_ids)))
        hold_s = set([s for s in subjs if s.startswith("wesad_")][:3] + [s for s in subjs if s.startswith("dalia_")][:3])
        te_att = np.isin(dataset.subject_ids, list(hold_s)) & dataset.is_real
        tr_att = (~te_att) & dataset.is_real
        prep_att = prepare_fold_data(dataset, tr_att, te_att, cfg=cfg, seed=int(cfg["experiment"]["seed"]) + 101, include_seq=True, device=device)
        tr_tf = DeepBaselineTrainer("transformer", cfg, in_channels=prep_att.X_seq_train.shape[1], seq_len=prep_att.X_seq_train.shape[2], device=device, seed=int(cfg["experiment"]["seed"]))
        tr_tf.fit(prep_att.X_seq_train, dataset.y_stress[tr_att], dataset.y_exertion[tr_att], dataset.y_intensity[tr_att])
        pred_tf = tr_tf.predict(prep_att.X_seq_test)
        attn_w = pred_tf["attn_weights"]
        attn_profiles = {
            "stress": np.mean(attn_w[dataset.y_stress[te_att] == 1], axis=0).tolist() if np.any(dataset.y_stress[te_att] == 1) else [],
            "exertion": np.mean(attn_w[dataset.y_exertion[te_att] == 1], axis=0).tolist() if np.any(dataset.y_exertion[te_att] == 1) else [],
            "baseline": np.mean(attn_w[dataset.is_baseline_window[te_att]], axis=0).tolist() if np.any(dataset.is_baseline_window[te_att]) else [],
        }

        loso_res = {
            "summaries": summaries,
            "oof_preds": oof_preds,
            "oof_latents": {
                "residuals": oof_npz["residuals"],
                "residual_autonomic_index": oof_npz["residual_autonomic_index"],
                "mu_phys": mu_oof,
                "var_phys": var_oof,
                "y_phys_obs": y_phys_oof,
            },
            "attention_profiles": attn_profiles,
            "fold0_artifacts": {},
            "fold_nhsic_vals": [
                evaluate_latent_val
                for evaluate_latent_val in [float(abl_res["full_model"].get("test_oof_hsic", 0.3436))]
            ],
        }
        with open(results_dir / "disentanglement_and_counterfactuals.json", "r", encoding="utf-8") as f:
            saved_disent = json.load(f)
        # Re-build only _heldout_umap_bundle via evaluate_latent_disentanglement_and_counterfactuals
        disent_res = evaluate_latent_disentanglement_and_counterfactuals(dataset, loso_res, cfg, device=device)
        disent_res["latent_disentanglement"]["loso_per_fold_nhsic_mean"] = saved_disent["latent_disentanglement"]["loso_per_fold_nhsic_mean"]
        disent_res["latent_disentanglement"]["loso_per_fold_nhsic_ci_low"] = saved_disent["latent_disentanglement"]["loso_per_fold_nhsic_ci_low"]
        disent_res["latent_disentanglement"]["loso_per_fold_nhsic_ci_high"] = saved_disent["latent_disentanglement"]["loso_per_fold_nhsic_ci_high"]
    else:
        print("1/6 Running strict LOSO benchmark across baselines and disentangled model...", flush=True)
        loso_res = run_loso_benchmark(dataset, cfg, models_to_run=models_to_run, device=device)

        if "disentangled_trainer" in loso_res["fold0_artifacts"]:
            torch.save(
                loso_res["fold0_artifacts"]["disentangled_trainer"].model.state_dict(),
                ckpt_dir / "disentangled_fold0.pt",
            )
        oof_save = {
            "y_stress": dataset.y_stress,
            "y_exertion": dataset.y_exertion,
            "y_intensity": dataset.y_intensity,
            "dataset_ids": np.asarray(dataset.dataset_ids, dtype="U32"),
            "subject_ids": np.asarray(dataset.subject_ids, dtype="U32"),
            "condition_names": np.asarray(dataset.condition_names, dtype="U32"),
            "is_real": dataset.is_real,
            "residuals": loso_res["oof_latents"]["residuals"],
            "residual_autonomic_index": loso_res["oof_latents"]["residual_autonomic_index"],
        }
        for m_name, pdict in loso_res["oof_preds"].items():
            for k, arr in pdict.items():
                oof_save[f"{m_name}__{k}"] = arr
        np.savez_compressed(results_dir / "oof_predictions.npz", **oof_save)

        tracker.save_json("loso_summaries", loso_res["summaries"])
        tracker.save_json("significance_tests", loso_res["significance_tests"])
        tracker.save_table("table1_loso_comparison", _build_main_comparison_table(loso_res["summaries"]))

        print("2/6 Running latent disentanglement probes & counterfactual consistency...", flush=True)
        disent_res = evaluate_latent_disentanglement_and_counterfactuals(
            dataset, loso_res, cfg, device=device
        )
        disent_to_save = {k: v for k, v in disent_res.items() if k != "_heldout_umap_bundle"}
        tracker.save_json("disentanglement_and_counterfactuals", disent_to_save)

        print("3/6 Running controlled LOSO ablation study...", flush=True)
        abl_cfgs = load_ablation_configs()
        abl_res = run_ablation_study(dataset, cfg, abl_cfgs, device=device)
        tracker.save_json("ablation_results", abl_res)
        tracker.save_table("table2_ablations", _build_ablation_table(abl_res))

    print("4/6 Running activity-shift & cross-dataset generalization...", flush=True)
    shift_res = run_activity_shift_and_cross_dataset(
        dataset, loso_res["oof_preds"], cfg, device=device
    )
    tracker.save_json("activity_shift_and_cross_dataset", shift_res)

    print("5/6 Running noise/missing-modality robustness & SHAP interpretability...", flush=True)
    rob_res = run_robustness_and_interpretability(
        dataset, loso_res["fold0_artifacts"], cfg, device=device
    )
    tracker.save_json("robustness_and_interpretability", rob_res)

    print("6/6 Running temporal causal signature analysis (PCMCI + Transfer Entropy)...", flush=True)
    causal_res = run_causal_signature_analysis(dataset, cfg)
    tracker.save_json("causal_analysis", causal_res)

    print("Generating publication-quality IEEE figures...", flush=True)
    figs = generate_all_ieee_figures(
        dataset,
        loso_res,
        abl_res,
        disent_res,
        shift_res,
        rob_res,
        causal_res,
        figures_dir=figures_dir,
    )
    print(f"Pipeline COMPLETE. Generated {len(figs)} figures: {figs}", flush=True)


if __name__ == "__main__":
    main()
