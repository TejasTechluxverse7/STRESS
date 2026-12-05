"""Run and verify all 3 journal-publication upgrades under strict 26-subject LOSO."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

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

from prepare_data import load_windowed_cache
from stress_disentangle.config import load_config, resolve_device, set_global_seed
from stress_disentangle.evaluation import ExperimentTracker
from stress_disentangle.evaluation.upgrades import (
    evaluate_identifiability_and_abstention,
    run_confound_audit_and_residual_ablation,
)
from stress_disentangle.visualization import generate_upgrade_figures


def _fmt_mean_sd_ci(st: dict[str, Any], scale: float = 1.0) -> str:
    if not st or st.get("n_subjects", 0) == 0 or np.isnan(st.get("mean", float("nan"))):
        return "N/A"
    m = st["mean"] * scale
    sd = st["std"] * scale
    lo = st["ci_low"] * scale
    hi = st["ci_high"] * scale
    return f"{m:.3f} +/- {sd:.3f} [{lo:.3f}, {hi:.3f}]"


def _build_audit_or_residual_table(
    summaries: dict[str, Any],
    holm_tests: dict[str, Any],
    model_order: list[str],
    is_residual: bool = False,
) -> pd.DataFrame:
    rows = []
    for m_name in model_order:
        if m_name not in summaries:
            continue
        ss = summaries[m_name]["subject_stats"]
        ps = summaries[m_name]["pooled_stress"]
        pe = summaries[m_name]["pooled_exertion"]

        p_holm_sf1 = None
        p_holm_fpr = None
        if not is_residual:
            if m_name in holm_tests.get("stress_macro_f1", {}):
                p_holm_sf1 = holm_tests["stress_macro_f1"][m_name]["wilcoxon_p_holm"]
            if m_name in holm_tests.get("ex_stress_fpr", {}):
                p_holm_fpr = holm_tests["ex_stress_fpr"][m_name]["wilcoxon_p_holm"]
        else:
            if m_name == "xgb_plus_residual":
                p_holm_sf1 = holm_tests["stress_macro_f1"]["xgb_plus_vs_no_residual"]["wilcoxon_p_holm"]
                p_holm_fpr = holm_tests["ex_stress_fpr"]["xgb_plus_vs_no_residual"]["wilcoxon_p_holm"]
            elif m_name == "disentangled_identifiable":
                p_holm_sf1 = holm_tests["stress_macro_f1"]["disentangled_plus_vs_no_residual"]["wilcoxon_p_holm"]
                p_holm_fpr = holm_tests["ex_stress_fpr"]["disentangled_plus_vs_no_residual"]["wilcoxon_p_holm"]

        rows.append(
            {
                "Model": m_name,
                "Stress_MacroF1_Subj": _fmt_mean_sd_ci(ss["stress_macro_f1"]),
                "Stress_BalAcc_Subj": _fmt_mean_sd_ci(ss["stress_balanced_accuracy"]),
                "Stress_AUROC_Subj": _fmt_mean_sd_ci(ss["stress_auroc"]),
                "Stress_ECE_Subj": _fmt_mean_sd_ci(ss["stress_ece"]),
                "Stress_MacroF1_Pooled": ps.get("macro_f1"),
                "Stress_AUROC_Pooled": ps.get("auroc"),
                "Exertion_MacroF1_Subj": _fmt_mean_sd_ci(ss["exertion_macro_f1"]),
                "Exertion_AUROC_Subj": _fmt_mean_sd_ci(ss["exertion_auroc"]),
                "Exertion_AUROC_Pooled": pe.get("auroc"),
                "Exercise_Stress_FPR_Subj_Pct": _fmt_mean_sd_ci(ss["ex_stress_fpr"], scale=100.0),
                "Exercise_Stress_FPR_Pooled": summaries[m_name]["pooled_ex_stress_fpr"],
                "Wilcoxon_Holm_p_MacroF1": p_holm_sf1,
                "Wilcoxon_Holm_p_ExFPR": p_holm_fpr,
            }
        )
    return pd.DataFrame(rows)


def _build_abstention_table(ident_res: dict[str, Any]) -> pd.DataFrame:
    ops = ident_res["abstention_operating_points"]
    holm = ident_res["abstention_holm_tests"]
    rows = []
    for pname, st in ops.items():
        ss = st["subject_stats"]
        ps = st["pooled_stress"]
        p_holm_f1 = holm.get("stress_macro_f1", {}).get(pname, {}).get("wilcoxon_p_holm")
        rows.append(
            {
                "Policy": pname,
                "Overall_Coverage_Pct": round(st["coverage_overall"] * 100.0, 2),
                "WESAD_Coverage_Pct": round(st["coverage_wesad_stress_eval"] * 100.0, 2),
                "DaLiA_Exercise_Kept_Pct": round(st["coverage_dalia_exercise"] * 100.0, 2),
                "Stress_MacroF1_Subj": _fmt_mean_sd_ci(ss["stress_macro_f1"]),
                "Stress_BalAcc_Subj": _fmt_mean_sd_ci(ss["stress_balanced_accuracy"]),
                "Stress_AUROC_Subj": _fmt_mean_sd_ci(ss["stress_auroc"]),
                "Stress_ECE_Subj": _fmt_mean_sd_ci(ss["stress_ece"]),
                "Stress_MacroF1_Pooled": ps.get("macro_f1"),
                "Uncond_Ex_Stress_FPR_Pct": round(st["unconditional_ex_stress_fpr_with_abstention"] * 100.0, 2),
                "Cond_Ex_Stress_FPR_Subj_Pct": _fmt_mean_sd_ci(ss["ex_stress_fpr"], scale=100.0),
                "Wilcoxon_Holm_p_vs_NoAbst_MacroF1": p_holm_f1,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    set_global_seed(int(cfg["experiment"]["seed"]), deterministic=bool(cfg["experiment"].get("deterministic", True)))
    device = resolve_device(str(cfg["experiment"].get("device", "auto")))
    interim_dir = Path(cfg["paths"]["interim_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    figures_dir = Path(cfg["paths"]["figures_dir"])

    cache_file = interim_dir / "windowed_combined.npz"
    if not cache_file.exists():
        raise FileNotFoundError(f"Expected combined dataset cache at {cache_file}")
    dataset = load_windowed_cache(cache_file)
    print(f"Loaded combined dataset: {len(dataset.y_stress)} windows, {len(np.unique(dataset.subject_ids))} subjects.", flush=True)

    oof_path = results_dir / "oof_predictions.npz"
    oof_npz = np.load(oof_path, allow_pickle=False) if oof_path.exists() else None

    print("Running Upgrades 1-3 across strict 26-subject LOSO...", flush=True)
    audit_res = run_confound_audit_and_residual_ablation(dataset, cfg, oof_npz=oof_npz, device=device)

    print("Evaluating Upgrade 2 identifiability curves and selective abstention...", flush=True)
    ident_res = evaluate_identifiability_and_abstention(
        dataset, audit_res["oof"]["disentangled_identifiable"], cfg
    )

    tracker = ExperimentTracker(results_dir)
    # Save compact OOF arrays for upgrades
    oof_save: dict[str, Any] = {
        "y_stress": dataset.y_stress,
        "y_exertion": dataset.y_exertion,
        "dataset_ids": np.asarray(dataset.dataset_ids, dtype="U32"),
        "subject_ids": np.asarray(dataset.subject_ids, dtype="U32"),
        "is_real": dataset.is_real,
    }
    for m_name, d in audit_res["oof"].items():
        for k, arr in d.items():
            oof_save[f"{m_name}__{k}"] = arr
    np.savez_compressed(results_dir / "oof_upgrades.npz", **oof_save)

    audit_models = [
        "shortcut_subject_id",
        "shortcut_dataset_id",
        "shortcut_protocol_position",
        "shortcut_acc_only",
        "shortcut_all_confounds",
        "xgb_no_residual",
        "disentangled_identifiable",
    ]
    res_models = [
        "xgb_no_residual",
        "xgb_plus_residual",
        "disentangled_no_residual",
        "disentangled_identifiable",
    ]

    tracker.save_json(
        "upgrade1_confound_audit",
        {
            "summaries": {k: audit_res["summaries"][k] for k in audit_models},
            "confound_holm_tests": audit_res["confound_holm_tests"],
        },
    )
    tracker.save_json("upgrade2_identifiability", ident_res)
    tracker.save_json(
        "upgrade3_residual_ablation",
        {
            "summaries": {k: audit_res["summaries"][k] for k in res_models},
            "residual_holm_tests": audit_res["residual_holm_tests"],
        },
    )

    t3 = _build_audit_or_residual_table(
        audit_res["summaries"], audit_res["confound_holm_tests"], audit_models, is_residual=False
    )
    t4 = _build_abstention_table(ident_res)
    t5 = _build_audit_or_residual_table(
        audit_res["summaries"], audit_res["residual_holm_tests"], res_models, is_residual=True
    )
    tracker.save_table("table3_confound_audit", t3)
    tracker.save_table("table4_abstention_operating_points", t4)
    tracker.save_table("table5_residual_ablation", t5)

    figs = generate_upgrade_figures(audit_res, ident_res, figures_dir)
    print(f"Upgrades COMPLETE. Generated figures: {figs}", flush=True)


if __name__ == "__main__":
    main()
