"""IEEE journal figures for Confound Audit, Identifiability/Abstention, and Residual Ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .ieee_figures import _apply_ieee_style, _save_fig


def plot_fig11_confound_audit(audit_res: dict[str, Any], out_dir: Path) -> None:
    """Figure 11: Confound Audit comparing shortcut baselines vs full & disentangled models."""
    summaries = audit_res["summaries"]
    order = [
        ("shortcut_subject_id", "Subject-ID Prior"),
        ("shortcut_dataset_id", "Dataset-ID Only"),
        ("shortcut_protocol_position", "Protocol-Pos Only"),
        ("shortcut_acc_only", "ACC-Only"),
        ("shortcut_all_confounds", "All Shortcuts"),
        ("xgb_no_residual", "XGBoost (All Signals)"),
        ("disentangled_identifiable", "Disentangled (Ours)"),
    ]
    names = [lbl for k, lbl in order if k in summaries]
    keys = [k for k, _ in order if k in summaries]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    yp = np.arange(len(keys))

    def _bar_panel(ax, metric_key, title, xlabel, is_pct=False, xlim=None):
        vals, err_lo, err_hi = [], [], []
        for k in keys:
            st = summaries[k]["subject_stats"][metric_key]
            m = st["mean"] * (100.0 if is_pct else 1.0)
            lo = max(0.0, (st["mean"] - st["ci_low"]) * (100.0 if is_pct else 1.0))
            hi = max(0.0, (st["ci_high"] - st["mean"]) * (100.0 if is_pct else 1.0))
            vals.append(0.0 if np.isnan(m) else m)
            err_lo.append(0.0 if np.isnan(lo) else lo)
            err_hi.append(0.0 if np.isnan(hi) else hi)
        cols = ["#2E7D32" if k == "disentangled_identifiable" else ("#FB8C00" if "xgb" in k else "#78909C") for k in keys]
        ax.barh(yp, vals, xerr=[err_lo, err_hi], color=cols, alpha=0.9, capsize=3)
        ax.set_yticks(yp)
        ax.set_yticklabels(names if ax is axes[0] else [""] * len(keys), fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        if xlim:
            ax.set_xlim(*xlim)
        ax.invert_yaxis()

    _bar_panel(axes[0], "stress_macro_f1", "WESAD Stress Macro-F1\n(Subject Mean ± 95% CI)", "Macro-F1", xlim=(0.0, 1.05))
    _bar_panel(axes[1], "stress_auroc", "WESAD Stress AUROC\n(Subject Mean ± 95% CI)", "AUROC", xlim=(0.4, 1.05))
    _bar_panel(axes[2], "ex_stress_fpr", "Exercise False Stress Rate\n(Lower is Better)", "False Stress Rate (%)", is_pct=True, xlim=(0.0, 108.0))

    fig.suptitle("Upgrade 1 — Confound Audit Under Strict 26-Subject LOSO", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig11_confound_audit")


def plot_fig12_identifiability_and_abstention(ident_res: dict[str, Any], out_dir: Path) -> None:
    """Figure 12: Stress-Detectability-vs-Exertion-Intensity Curve & Risk-Coverage Curve."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Stress Detectability vs Exertion Intensity
    ax = axes[0]
    bins = ident_res["detectability_vs_intensity_bins"]
    if bins:
        x_int = [b["mean_intensity"] for b in bins]
        y_det = [b["detectability_subj_mean"] for b in bins]
        y_lo = [b["detectability_ci_low"] for b in bins]
        y_hi = [b["detectability_ci_high"] for b in bins]
        ax.plot(x_int, y_det, marker="o", lw=2.2, color="#1565C0", label="Stress Detectability $d(x)$")
        ax.fill_between(x_int, y_lo, y_hi, color="#1565C0", alpha=0.20, label="Subject 95% CI")
        for b in bins:
            ax.annotate(
                f"n={b['n_windows']}",
                (b["mean_intensity"], b["detectability_subj_mean"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7.2,
            )
    ax.axhline(0.50, color="#C62828", ls="--", lw=1.2, label="Abstention Threshold $\\tau=0.50$")
    ax.set_xlabel("Predicted Exertion Intensity $\\hat{I}(z_{activity})$")
    ax.set_ylabel("Stress Detectability Score $d(x)$")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Stress Detectability vs. Exertion Intensity")
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel B: Risk-Coverage Curve
    ax = axes[1]
    rc_det = ident_res["risk_coverage_detectability"]
    rc_naive = ident_res["risk_coverage_naive_confidence"]
    cov_d = [r["coverage"] * 100.0 for r in rc_det]
    risk_d = [r["joint_risk"] * 100.0 for r in rc_det]
    ex_d = [r["exercise_stress_fpr"] * 100.0 for r in rc_det]
    cov_n = [r["coverage"] * 100.0 for r in rc_naive]
    risk_n = [r["joint_risk"] * 100.0 for r in rc_naive]

    ax.plot(cov_d, risk_d, marker="o", lw=2.2, color="#2E7D32", label=f"Detectability $d(x)$ Joint Risk (AURC={ident_res['aurc_detectability']:.3f})")
    ax.plot(cov_n, risk_n, marker="s", lw=1.8, ls="--", color="#FB8C00", label=f"Max-Prob $|2p_s-1|$ Risk (AURC={ident_res['aurc_naive_confidence']:.3f})")
    ax.plot(cov_d, ex_d, marker="^", lw=1.6, ls=":", color="#6A1B9A", label="Accepted Exercise False Stress (%)")
    ax.set_xlabel("Coverage (% Accepted Windows)")
    ax.set_ylabel("Selective Error / False Alarm Risk (%)")
    ax.set_title("Risk-Coverage Curve with Abstention")
    ax.invert_xaxis()
    ax.legend(loc="best", fontsize=7.3)

    fig.suptitle("Upgrade 2 — Identifiability-Aware Stress Estimation & Selective Abstention", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig12_identifiability_and_abstention")


def plot_fig13_residual_ablation(audit_res: dict[str, Any], out_dir: Path) -> None:
    """Figure 13: Physiology-Informed Residual Ablation across XGBoost & Disentangled Models."""
    summaries = audit_res["summaries"]
    variants = [
        ("xgb_no_residual", "XGBoost (No Residual)"),
        ("xgb_plus_residual", "XGBoost (+HR/EDA Residual)"),
        ("disentangled_no_residual", "Disentangled (No Residual)"),
        ("disentangled_identifiable", "Disentangled (+HR/EDA Residual)"),
    ]
    keys = [k for k, _ in variants if k in summaries]
    labels = [lbl for k, lbl in variants if k in summaries]

    fig, axes = plt.subplots(1, 4, figsize=(14.0, 3.8))
    xp = np.arange(len(keys))
    colors = ["#90A4AE", "#FB8C00", "#7E57C2", "#2E7D32"]

    panels = [
        ("stress_macro_f1", "Stress Macro-F1 (↑)", "Macro-F1", False),
        ("stress_balanced_accuracy", "Balanced Accuracy (↑)", "Balanced Acc", False),
        ("stress_ece", "Stress ECE (↓)", "ECE", False),
        ("ex_stress_fpr", "Exercise Stress FPR (↓)", "False Stress Rate (%)", True),
    ]
    for ax, (mkey, title, ylabel, is_pct) in zip(axes, panels):
        vals = [summaries[k]["subject_stats"][mkey]["mean"] * (100.0 if is_pct else 1.0) for k in keys]
        elo = [max(0.0, (summaries[k]["subject_stats"][mkey]["mean"] - summaries[k]["subject_stats"][mkey]["ci_low"]) * (100.0 if is_pct else 1.0)) for k in keys]
        ehi = [max(0.0, (summaries[k]["subject_stats"][mkey]["ci_high"] - summaries[k]["subject_stats"][mkey]["mean"]) * (100.0 if is_pct else 1.0)) for k in keys]
        ax.bar(xp, vals, yerr=[elo, ehi], color=colors[: len(keys)], alpha=0.92, capsize=3)
        ax.set_xticks(xp)
        ax.set_xticklabels(["XGB\nBase", "XGB\n+Res", "Disent\nNoRes", "Disent\n+Res"], fontsize=7.6)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    fig.suptitle("Upgrade 3 — Activity-Conditioned HR/EDA Residual Ablation (26-Subject LOSO)", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig13_residual_ablation")


def generate_upgrade_figures(
    audit_res: dict[str, Any],
    ident_res: dict[str, Any],
    figures_dir: str | Path,
) -> list[str]:
    """Generate IEEE figures 11-13 for all three journal upgrades."""
    _apply_ieee_style()
    out_dir = Path(figures_dir)
    plot_fig11_confound_audit(audit_res, out_dir)
    plot_fig12_identifiability_and_abstention(ident_res, out_dir)
    plot_fig13_residual_ablation(audit_res, out_dir)
    return ["fig11_confound_audit.png", "fig12_identifiability_and_abstention.png", "fig13_residual_ablation.png"]
