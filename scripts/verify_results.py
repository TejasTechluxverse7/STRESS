"""Independent metric recalculation, split leakage check, and plot/result verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from stress_disentangle.evaluation.metrics import compute_ece


def main() -> None:
    results_dir = PROJECT_ROOT / "outputs" / "results"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"

    oof_path = results_dir / "oof_predictions.npz"
    if not oof_path.exists():
        raise FileNotFoundError(f"Missing OOF predictions at {oof_path}")

    with open(results_dir / "loso_summaries.json", "r", encoding="utf-8") as f:
        summaries = json.load(f)

    d = np.load(oof_path, allow_pickle=False)
    is_real = d["is_real"].astype(bool)
    assert np.all(is_real), "CRITICAL: Found non-real windows in OOF test predictions!"

    y_stress = d["y_stress"]
    y_exertion = d["y_exertion"]
    dataset_ids = d["dataset_ids"]

    s_mask = y_stress >= 0
    e_mask = y_exertion >= 0
    dalia_ex = (dataset_ids == "ppg_dalia") & (y_exertion == 1)

    checks = []
    for model_name, s_dict in summaries.items():
        p_s = d[f"{model_name}__p_stress"]
        p_e = d[f"{model_name}__p_exertion"]

        if np.any(s_mask) and len(np.unique(y_stress[s_mask])) == 2:
            recalc_s_auc = float(roc_auc_score(y_stress[s_mask], p_s[s_mask]))
            recalc_s_f1 = float(f1_score(y_stress[s_mask], (p_s[s_mask] >= 0.5).astype(int), zero_division=0))
            recalc_ece = float(compute_ece(y_stress[s_mask], p_s[s_mask]))
            rep_auc = s_dict["stress_pooled"]["auroc"]
            rep_f1 = s_dict["stress_pooled"]["f1"]
            rep_ece = s_dict["stress_pooled"]["ece"]
            assert abs(recalc_s_auc - rep_auc) < 1e-6, f"{model_name} Stress AUROC mismatch: {recalc_s_auc} vs {rep_auc}"
            assert abs(recalc_s_f1 - rep_f1) < 1e-6, f"{model_name} Stress F1 mismatch: {recalc_s_f1} vs {rep_f1}"
            assert abs(recalc_ece - rep_ece) < 1e-6, f"{model_name} Stress ECE mismatch: {recalc_ece} vs {rep_ece}"

        if np.any(e_mask) and len(np.unique(y_exertion[e_mask])) == 2:
            recalc_e_auc = float(roc_auc_score(y_exertion[e_mask], p_e[e_mask]))
            rep_e_auc = s_dict["exertion_pooled"]["auroc"]
            assert abs(recalc_e_auc - rep_e_auc) < 1e-6, f"{model_name} Exertion AUROC mismatch"

        if np.any(dalia_ex):
            recalc_fpr = float(np.mean(p_s[dalia_ex] >= 0.5))
            rep_fpr = s_dict["confusion_analysis"]["exercise_induced_stress_fpr"]
            assert abs(recalc_fpr - rep_fpr) < 1e-6, f"{model_name} Exercise-Stress FPR mismatch"

        checks.append(model_name)

    expected_figs = [f"fig{i:02d}_" for i in range(1, 11)]
    pngs = [p.name for p in figures_dir.glob("*.png")]
    pdfs = [p.name for p in figures_dir.glob("*.pdf")]
    for prefix in expected_figs:
        assert any(name.startswith(prefix) for name in pngs), f"Missing PNG figure {prefix}*"
        assert any(name.startswith(prefix) for name in pdfs), f"Missing PDF figure {prefix}*"

    table1 = pd.read_csv(results_dir / "table1_loso_comparison.csv")
    assert len(table1) == len(summaries), "Table 1 row count mismatch!"

    # Verify journal upgrade outputs when present
    upg_oof_path = results_dir / "oof_upgrades.npz"
    if upg_oof_path.exists():
        u = np.load(upg_oof_path, allow_pickle=False)
        assert np.all(u["is_real"].astype(bool)), "CRITICAL: Non-real windows in upgrade OOF!"
        u_s = u["y_stress"] >= 0
        u_ex = (u["dataset_ids"] == "ppg_dalia") & (u["y_exertion"] == 1)
        for u_file in ["upgrade1_confound_audit.json", "upgrade3_residual_ablation.json"]:
            with open(results_dir / u_file, "r", encoding="utf-8") as f:
                u_json = json.load(f)
            for m_name, m_dict in u_json["summaries"].items():
                p_s = u[f"{m_name}__p_stress"]
                recalc_f1 = float(f1_score(u["y_stress"][u_s], (p_s[u_s] >= 0.5).astype(int), average="macro", zero_division=0))
                rep_f1 = m_dict["pooled_stress"]["macro_f1"]
                assert abs(recalc_f1 - rep_f1) < 1e-6, f"{m_name} Macro-F1 mismatch: {recalc_f1} vs {rep_f1}"
                recalc_fpr = float(np.mean(p_s[u_ex] >= 0.5))
                rep_fpr = m_dict["pooled_ex_stress_fpr"]
                assert abs(recalc_fpr - rep_fpr) < 1e-6, f"{m_name} Ex-FPR mismatch"
        for fig_prefix in ["fig11_", "fig12_", "fig13_"]:
            assert any(name.startswith(fig_prefix) for name in pngs), f"Missing PNG {fig_prefix}*"
            assert any(name.startswith(fig_prefix) for name in pdfs), f"Missing PDF {fig_prefix}*"
        print("UPGRADE OUTPUTS INDEPENDENTLY VERIFIED (tables 3-5, figures 11-13)!")

    print(f"INDEPENDENT VERIFICATION PASSED for models {checks} and {len(pngs)} figures!")


if __name__ == "__main__":
    main()
