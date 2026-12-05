"""IEEE-style publication figure suite driven strictly by verified experimental outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns
import umap
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix

from ..data.schema import WindowedDataset
from ..features.pipeline import PHYSIOLOGICAL_TARGET_NAMES


def _apply_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig01_architecture(out_dir: Path) -> None:
    """Figure 1: Complete Counterfactual Disentanglement Architecture Schematic."""
    fig, ax = plt.subplots(figsize=(12.2, 5.5))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EEF4FA", ec="#2B5B84", lw=1.3, fs=8.0):
        p = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12", fc=fc, ec=ec, lw=lw
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="medium")

    def arrow(x1, y1, x2, y2, color="#333333", ls="-", rad=0.0):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, linestyle=ls, connectionstyle=f"arc3,rad={rad}"),
        )

    box(0.2, 3.55, 1.85, 1.35, "Wrist Wearable\nBVP (64 Hz)\nEDA (4 Hz)\nTEMP (4 Hz)\nACC (32 Hz)", fc="#F4F6F8", ec="#455A64")
    box(0.2, 0.7, 1.85, 2.05, "Conditioning & SQI\n60s Win / 5s Stride\nHR/HRV + cvxEDA\nENMO/Jerk/Cadence\nBaseline Calibration", fc="#F4F6F8", ec="#455A64")
    arrow(1.12, 3.47, 1.12, 2.83)

    box(2.55, 3.65, 2.1, 1.2, "Activity-Conditioned\nPhysio Predictor\n$\\hat{\\mu}(a),\\ \\hat{\\sigma}^2(a)$\n(Non-Stress Train)", fc="#FFF3E0", ec="#E65100")
    box(2.55, 1.85, 2.1, 1.15, "Standardized\nPhysio Residuals\n$r = (y - \\hat{\\mu}(a))/\\hat{\\sigma}(a)$", fc="#FDECEA", ec="#B71C1C")
    box(2.55, 0.3, 2.1, 0.95, "Kinematic Activity\nFeatures $x_{act}$ (ACC)", fc="#E8F5E9", ec="#1B5E20")

    arrow(2.13, 2.1, 2.47, 4.2)
    arrow(2.13, 1.75, 2.47, 2.4)
    arrow(2.13, 1.1, 2.47, 0.78)
    arrow(3.6, 3.57, 3.6, 3.08)

    box(5.2, 3.45, 1.9, 1.35, "Affect Encoder\n$E_{aff}(r, x_{phys})$\n$\\rightarrow z_{affect} \\in \\mathbb{R}^{16}$", fc="#F3E5F5", ec="#6A1B9A")
    box(5.2, 0.5, 1.9, 1.35, "Activity Encoder\n$E_{act}(x_{act}, x_{phys})$\n$\\rightarrow z_{activity} \\in \\mathbb{R}^{16}$", fc="#E8F5E9", ec="#2E7D32")

    arrow(4.73, 2.5, 5.12, 4.0)
    arrow(4.73, 0.85, 5.12, 1.05)
    arrow(4.73, 2.15, 5.12, 1.35)

    ax.annotate("", xy=(6.15, 3.35), xytext=(6.15, 1.95), arrowprops=dict(arrowstyle="<->", color="#880E4F", lw=1.4, linestyle="--"))
    ax.text(6.15, 2.65, "nHSIC($z_{act}, z_{aff}$)\n+ GRL Adversaries\n(Cross-Attr & Domain)", ha="center", va="center", fontsize=7.0, color="#880E4F", bbox=dict(boxstyle="round,pad=0.22", fc="#FCE4EC", ec="#880E4F", lw=0.8))

    box(7.85, 2.0, 1.9, 1.3, "Decoder & CF Swap\n$(z_{act}^{(\\pi)}, z_{aff}) \\rightarrow \\hat{x}_{phys}^{cf}$\nRe-encode Cycle\n(Train Only)", fc="#E3F2FD", ec="#0D47A1")
    arrow(7.18, 3.85, 7.77, 2.85)
    arrow(7.18, 1.45, 7.77, 2.45)

    box(10.35, 3.9, 1.6, 0.95, "$P(\\mathrm{Stress})$\nfrom $z_{affect}$", fc="#F3E5F5", ec="#6A1B9A")
    box(10.35, 2.15, 1.6, 1.05, "$P(\\mathrm{Stress},\\mathrm{Exert})$\nFréchet-Coherent", fc="#EDE7F6", ec="#311B92")
    box(10.35, 0.4, 1.6, 1.15, "$P(\\mathrm{Exertion})$ &\nIntensity $\\hat{I} \\in [0,1]$\nfrom $z_{activity}$", fc="#E8F5E9", ec="#2E7D32")

    arrow(7.18, 4.35, 10.27, 4.38)
    arrow(7.18, 0.95, 10.27, 0.95)
    arrow(7.18, 4.1, 10.27, 2.85, rad=-0.34)
    arrow(7.18, 1.2, 10.27, 2.45, rad=0.34)

    ax.set_title("Proposed Counterfactual Stress-Exertion Disentanglement Architecture", pad=10)
    _save_fig(fig, out_dir, "fig01_architecture")


def plot_fig02_signal_comparisons(dataset: WindowedDataset, out_dir: Path) -> None:
    """Figure 2: Real physiological feature distributions across stress and physical exertion conditions."""
    cond_specs = [
        ("wesad", "baseline", "WESAD\nBaseline"),
        ("wesad", "stress", "WESAD\nStress (TSST)"),
        ("wesad", "meditation", "WESAD\nMeditation"),
        ("ppg_dalia", "sitting", "DaLiA\nSitting"),
        ("ppg_dalia", "walking", "DaLiA\nWalking"),
        ("ppg_dalia", "cycling", "DaLiA\nCycling"),
        ("ppg_dalia", "stairs", "DaLiA\nStairs"),
    ]
    feats_to_plot = [
        ("bvp_hr_mean", "Heart Rate (bpm)"),
        ("bvp_rmssd_ms", "RMSSD (ms)"),
        ("eda_scr_rate_per_min", "SCR Rate (peaks/min)"),
        ("acc_enmo_mean", "ACC ENMO (g)"),
    ]
    available_conds = [
        (ds, c, lbl)
        for ds, c, lbl in cond_specs
        if np.any((dataset.dataset_ids == ds) & (dataset.condition_names == c))
    ]
    if not available_conds:
        return

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    palette = sns.color_palette("Set2", len(available_conds))
    for ax, (fname, ylabel) in zip(axes.ravel(), feats_to_plot):
        if fname not in dataset.feature_names:
            continue
        f_idx = dataset.feature_names.index(fname)
        data_list, labels = [], []
        for ds, c, lbl in available_conds:
            m = (dataset.dataset_ids == ds) & (dataset.condition_names == c) & dataset.is_real
            vals = dataset.X_features[m, f_idx]
            vals = vals[np.isfinite(vals)]
            data_list.append(vals)
            labels.append(f"{lbl}\n(n={len(vals)})")
        bp = ax.boxplot(data_list, patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
    fig.suptitle("Wrist-Wearable Physiological Signatures Across Stress & Physical Activity Conditions", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig02_signal_comparisons")


def plot_fig03_observed_vs_predicted(
    dataset: WindowedDataset, oof_latents: dict[str, np.ndarray], out_dir: Path
) -> None:
    """Figure 3: Observed vs Activity-Predicted HR & SCR across physical motion levels."""
    if "acc_enmo_mean" not in dataset.feature_names:
        return
    enmo_idx = dataset.feature_names.index("acc_enmo_mean")
    enmo = dataset.X_features[:, enmo_idx]
    y_obs = oof_latents["y_phys_obs"]
    mu = oof_latents["mu_phys"]
    var = oof_latents["var_phys"]

    targets = [("bvp_hr_mean", "Standardized ΔHR"), ("eda_scr_rate_per_min", "Standardized ΔSCR Rate")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    rng = np.random.default_rng(42)
    nonstress = (dataset.y_stress != 1) & dataset.is_real
    stress = (dataset.y_stress == 1) & dataset.is_real

    for ax, (tname, ylabel) in zip(axes, targets):
        if tname not in PHYSIOLOGICAL_TARGET_NAMES:
            continue
        ti = PHYSIOLOGICAL_TARGET_NAMES.index(tname)
        ns_idx = np.where(nonstress)[0]
        if len(ns_idx) > 1200:
            ns_idx = rng.choice(ns_idx, size=1200, replace=False)

        ax.scatter(enmo[ns_idx], y_obs[ns_idx, ti], s=10, alpha=0.35, color="#1E88E5", label="Observed (Non-Stress / Exercise)")
        if np.any(stress):
            s_idx = np.where(stress)[0]
            if len(s_idx) > 600:
                s_idx = rng.choice(s_idx, size=600, replace=False)
            ax.scatter(enmo[s_idx], y_obs[s_idx, ti], s=14, alpha=0.55, color="#D81B60", marker="^", label="Observed (Psychological Stress)")

        # Binned predicted curve mu(a) +- 1.96 sigma(a)
        order = np.argsort(enmo)
        bins = np.array_split(order, 15)
        bx = [float(np.mean(enmo[b])) for b in bins if len(b) > 0]
        by = [float(np.mean(mu[b, ti])) for b in bins if len(b) > 0]
        bsig = [1.96 * float(np.mean(np.sqrt(var[b, ti]))) for b in bins if len(b) > 0]
        ax.plot(bx, by, color="#111111", lw=2.0, label="Activity-Predicted $\\hat{\\mu}(a)$")
        ax.fill_between(bx, np.array(by) - np.array(bsig), np.array(by) + np.array(bsig), color="#757575", alpha=0.22, label="95% Expected Band $\\pm 1.96\\hat{\\sigma}(a)$")
        ax.set_xlabel("Wrist Acceleration ENMO (g)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel}: Observed vs. Activity Expectation")
        ax.legend(loc="best", fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig03_observed_vs_predicted_phys")


def plot_fig04_residual_distributions(
    dataset: WindowedDataset, oof_latents: dict[str, np.ndarray], out_dir: Path
) -> None:
    """Figure 4: Standardized physiological residual distributions across Rest, Stress, and Exercise."""
    res = oof_latents["residuals"]
    comp_idx = oof_latents["residual_autonomic_index"]

    groups = {
        "Resting Baseline": (dataset.is_baseline_window) & dataset.is_real,
        "Psychological Stress (WESAD)": (dataset.y_stress == 1) & dataset.is_real,
        "Physical Exertion (DaLiA)": (dataset.dataset_ids == "ppg_dalia") & (dataset.y_exertion == 1) & dataset.is_real,
    }
    colors = {"Resting Baseline": "#43A047", "Psychological Stress (WESAD)": "#D81B60", "Physical Exertion (DaLiA)": "#1E88E5"}

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    panels = [
        (0, "HR Residual $r_{HR}$ (z-units)", "Cardiac HR Residual"),
        (6, "SCR Rate Residual $r_{SCR}$ (z-units)", "Electrodermal SCR Residual"),
        (-1, "Composite Autonomic Residual Index", "Signed Autonomic Residual"),
    ]
    for ax, (idx, xlabel, title) in zip(axes, panels):
        for gname, gmask in groups.items():
            if not np.any(gmask):
                continue
            vals = comp_idx[gmask] if idx == -1 else res[gmask, idx]
            vals = vals[np.isfinite(vals)]
            sns.kdeplot(vals, ax=ax, label=f"{gname} (μ={np.mean(vals):.2f})", color=colors[gname], lw=2.0, fill=True, alpha=0.18)
        ax.axvline(0.0, color="#333333", ls="--", lw=1.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7.0)

    fig.suptitle("Activity-Adjusted Physiological Residuals Isolate Stress from Physical Exertion", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig04_residual_distributions")


def plot_fig05_confusion_matrices(
    dataset: WindowedDataset, loso_res: dict[str, Any], out_dir: Path
) -> None:
    """Figure 5: Stress confusion matrices and Exercise-Induced Stress False Positive Rates."""
    oof_preds = loso_res["oof_preds"]
    summaries = loso_res["summaries"]
    models = [m for m in ["xgb", "transformer", "disentangled_full"] if m in oof_preds]
    if not models:
        models = list(oof_preds.keys())[:3]

    fig, axes = plt.subplots(1, len(models) + 1, figsize=(3.4 * (len(models) + 1), 3.6))
    s_mask = dataset.y_stress >= 0

    for ax, m_name in zip(axes[:-1], models):
        y_t = dataset.y_stress[s_mask]
        y_h = (oof_preds[m_name]["p_stress"][s_mask] >= 0.5).astype(int)
        cm = confusion_matrix(y_t, y_h, labels=[0, 1], normalize="true") * 100.0
        sns.heatmap(
            cm,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Non-Stress", "Stress"],
            yticklabels=["Non-Stress", "Stress"],
            vmin=0,
            vmax=100,
        )
        ax.set_xlabel("Predicted (%)")
        ax.set_ylabel("True Condition")
        ax.set_title(f"{m_name.upper()}\n(Stress AUROC={summaries[m_name]['stress_pooled'].get('auroc', float('nan')):.3f})")

    # Right panel: Exercise-induced false stress rate across all evaluated models
    ax_bar = axes[-1]
    all_models = list(summaries.keys())
    fprs = [summaries[m]["confusion_analysis"].get("exercise_induced_stress_fpr", float("nan")) * 100.0 for m in all_models]
    cis = [summaries[m]["confusion_analysis"].get("exercise_stress_fpr_ci", {}) for m in all_models]
    y_pos = np.arange(len(all_models))
    valid_vals = [v if np.isfinite(v) else 0.0 for v in fprs]
    err_lo = [max(0.0, v - (c.get("ci_low", v / 100.0) * 100.0)) if np.isfinite(v) else 0.0 for v, c in zip(valid_vals, cis)]
    err_hi = [max(0.0, (c.get("ci_high", v / 100.0) * 100.0) - v) if np.isfinite(v) else 0.0 for v, c in zip(valid_vals, cis)]
    bar_colors = ["#1B5E20" if m == "disentangled_full" else "#78909C" for m in all_models]
    ax_bar.barh(y_pos, valid_vals, xerr=[err_lo, err_hi], color=bar_colors, alpha=0.9, capsize=3)
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(all_models, fontsize=8)
    ax_bar.set_xlabel("Exercise False Stress Rate (%)")
    ax_bar.set_title("Stress FPR During Exercise\n(Lower is Better)")
    ax_bar.invert_yaxis()

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig05_confusion_matrices")


def plot_fig06_umap_latent_space(
    dataset: WindowedDataset,
    oof_latents: dict[str, np.ndarray],
    disent_metrics: dict[str, Any],
    out_dir: Path,
) -> None:
    """Figure 6: UMAP projections of held-out z_activity and z_affect latent spaces."""
    bundle = disent_metrics.get("_heldout_umap_bundle")
    if bundle is not None:
        ds_plot = bundle["dataset"]
        z_act_src = bundle["z_activity"]
        z_aff_src = bundle["z_affect"]
    else:
        ds_plot = dataset
        z_act_src = oof_latents["z_activity"]
        z_aff_src = oof_latents["z_affect"]

    rng = np.random.default_rng(42)
    n = len(ds_plot.y_stress)
    idx = np.arange(n)
    if n > 2500:
        idx = np.sort(rng.choice(idx, size=2500, replace=False))

    z_act = z_act_src[idx]
    z_aff = z_aff_src[idx]

    emb_act = umap.UMAP(n_neighbors=25, min_dist=0.25, random_state=42).fit_transform(z_act)
    emb_aff = umap.UMAP(n_neighbors=25, min_dist=0.25, random_state=42).fit_transform(z_aff)

    # Category labels for visual clarity
    cats = []
    for ds, ys, ye in zip(ds_plot.dataset_ids[idx], ds_plot.y_stress[idx], ds_plot.y_exertion[idx]):
        if ds == "wesad" and ys == 1:
            cats.append("WESAD Stress")
        elif ds == "wesad":
            cats.append("WESAD Non-Stress")
        elif ye == 1:
            cats.append("DaLiA Exertion")
        else:
            cats.append("DaLiA Sedentary")
    cats_arr = np.array(cats)
    cat_colors = {
        "WESAD Stress": "#D81B60",
        "WESAD Non-Stress": "#43A047",
        "DaLiA Exertion": "#1E88E5",
        "DaLiA Sedentary": "#FB8C00",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ld = disent_metrics.get("latent_disentanglement", {})
    for ax, emb, title in [
        (axes[0], emb_act, f"Activity Latent $z_{{activity}}$\n(Exertion Probe AUROC={ld.get('probe_auroc_exertion_from_z_activity', float('nan')):.2f}, Stress Leakage={ld.get('probe_auroc_stress_from_z_activity', float('nan')):.2f})"),
        (axes[1], emb_aff, f"Affect Latent $z_{{affect}}$\n(Stress Probe AUROC={ld.get('probe_auroc_stress_from_z_affect', float('nan')):.2f}, Exertion Leakage={ld.get('probe_auroc_exertion_from_z_affect', float('nan')):.2f})"),
    ]:
        for cname, ccol in cat_colors.items():
            m = cats_arr == cname
            if np.any(m):
                ax.scatter(emb[m, 0], emb[m, 1], s=10, alpha=0.6, color=ccol, label=cname)
        ax.set_xlabel("UMAP-1")
        ax.set_ylabel("UMAP-2")
        ax.set_title(title, fontsize=9)
        ax.legend(loc="best", fontsize=7.5, markerscale=1.6)

    fig.suptitle(f"Held-Out LOSO Disentangled Latent Spaces (Test nHSIC = {ld.get('test_oof_nhsic', float('nan')):.4f})", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig06_umap_latent_space")


def plot_fig07_causal_graphs(causal_res: dict[str, Any], out_dir: Path) -> None:
    """Figure 7: PCMCI directed causal graphs & Transfer Entropy matrices across Stress vs Exercise."""
    conds = causal_res.get("conditions", {})
    vars_list = causal_res.get("variables", [])
    if not conds or not vars_list:
        return

    # Select up to 3 representative conditions (Baseline, WESAD Stress, DaLiA Exercise)
    preferred = ["wesad_baseline", "wesad_stress", "ppg_dalia_cycling", "ppg_dalia_walking"]
    chosen = [c for c in preferred if c in conds]
    if not chosen:
        chosen = list(conds.keys())[:3]
    chosen = chosen[:3]

    short_names = {
        "acc_dyn_rms": "ACC",
        "bvp_hr_mean": "HR",
        "bvp_rmssd_ms": "RMSSD",
        "eda_phasic_mean": "EDA_ph",
        "eda_scr_rate_per_min": "SCR",
        "temp_slope_c_per_min": "dTEMP",
    }
    labels = [short_names.get(v, v) for v in vars_list]

    fig, axes = plt.subplots(2, len(chosen), figsize=(4.2 * len(chosen), 7.2))
    if len(chosen) == 1:
        axes = axes.reshape(2, 1)

    angles = np.linspace(0, 2 * np.pi, len(vars_list), endpoint=False)
    pos = {v: (np.cos(a), np.sin(a)) for v, a in zip(vars_list, angles)}

    for col, cname in enumerate(chosen):
        cdata = conds[cname]
        # Top row: PCMCI causal graph
        ax_g = axes[0, col]
        ax_g.set_xlim(-1.45, 1.45)
        ax_g.set_ylim(-1.45, 1.45)
        ax_g.axis("off")
        for v, lbl in zip(vars_list, labels):
            x, y = pos[v]
            ax_g.scatter([x], [y], s=950, color="#E3F2FD", edgecolors="#1565C0", linewidths=1.6, zorder=4)
            ax_g.text(x, y, lbl, ha="center", va="center", fontsize=7.4, fontweight="bold", zorder=5)

        sig_edges = [e for e in cdata.get("significant_edges", []) if e["source"] != e["target"]]
        # Keep strongest lag per (source, target) pair for readability
        best_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for e in sig_edges:
            k = (e["source"], e["target"])
            if k not in best_pair or abs(e["mci_r"]) > abs(best_pair[k]["mci_r"]):
                best_pair[k] = e
        for (src, tgt), e in best_pair.items():
            x1, y1 = pos[src]
            x2, y2 = pos[tgt]
            color = "#C62828" if e["mci_r"] > 0 else "#1565C0"
            lw = 1.0 + 3.0 * min(abs(e["mci_r"]), 0.6)
            ax_g.annotate(
                "",
                xy=(x2 * 0.82 + x1 * 0.18, y2 * 0.82 + y1 * 0.18),
                xytext=(x1 * 0.82 + x2 * 0.18, y1 * 0.82 + y2 * 0.18),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, connectionstyle="arc3,rad=0.14"),
                zorder=3,
            )
        ax_g.set_title(f"PCMCI Graph: {cname}\n({len(best_pair)} FDR-sig cross-edges)")

        # Bottom row: Transfer Entropy heatmap
        ax_h = axes[1, col]
        te = np.array(cdata["te_matrix"], dtype=float)
        sns.heatmap(
            te,
            annot=True,
            fmt=".3f",
            cmap="YlOrRd",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax_h,
            cbar=col == len(chosen) - 1,
            vmin=0.0,
        )
        ax_h.set_xlabel("Target (t)")
        ax_h.set_ylabel("Source (t - 5s)")
        ax_h.set_title(f"Transfer Entropy (nats): {cname}")

    fig.suptitle("Temporal Causal Discovery (PCMCI + FDR) & Transfer Entropy Across Physiological States", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig07_causal_graphs")


def plot_fig08_activity_shift_and_robustness(
    shift_res: dict[str, Any], rob_res: dict[str, Any], out_dir: Path
) -> None:
    """Figure 8: Activity-shift stratification, SNR noise curves, and missing-modality robustness."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))

    # Panel A: Activity-intensity stratified Exercise-Stress FPR
    ax = axes[0]
    strat = shift_res.get("activity_stratified", {})
    bins = ["low_sedentary", "moderate_activity", "high_vigorous"]
    bin_labels = ["Low / Sedentary", "Moderate", "High / Vigorous"]
    for m_name, color in [("xgb", "#FB8C00"), ("transformer", "#1E88E5"), ("disentangled_full", "#2E7D32")]:
        if m_name not in strat:
            continue
        vals = [strat[m_name].get(b, {}).get("stress_auroc", float("nan")) for b in bins]
        if all(np.isnan(v) for v in vals):
            vals = [strat[m_name].get(b, {}).get("exertion_auroc", float("nan")) for b in bins]
            ax.set_ylabel("Exertion AUROC")
        else:
            ax.set_ylabel("Stress AUROC")
        ax.plot(bin_labels, vals, marker="o", lw=2.0, color=color, label=m_name)
    ax.set_title("Activity-Bin Generalization")
    ax.set_ylim(0.4, 1.02)
    ax.legend(fontsize=7.5)

    # Panel B: SNR Noise Degradation
    ax = axes[1]
    noise_rows = rob_res.get("noise_robustness", [])
    if noise_rows:
        snrs = ["Clean" if r["snr_db"] > 100 else f"{int(r['snr_db'])}" for r in noise_rows]
        d_s = [r.get("disentangled_stress_auroc", float("nan")) for r in noise_rows]
        x_s = [r.get("xgb_stress_auroc", float("nan")) for r in noise_rows]
        ax.plot(snrs, d_s, marker="o", lw=2.0, color="#2E7D32", label="Disentangled (Stress)")
        if not all(np.isnan(x_s)):
            ax.plot(snrs, x_s, marker="s", lw=2.0, color="#FB8C00", ls="--", label="XGBoost (Stress)")
        ax.set_xlabel("Additive Noise SNR (dB)")
        ax.set_ylabel("Stress AUROC")
        ax.set_ylim(0.4, 1.02)
        ax.set_title("Noise Robustness Curve")
        ax.legend(fontsize=7.5)

    # Panel C: Missing Modality Robustness
    ax = axes[2]
    miss_rows = rob_res.get("missing_modality", [])
    if miss_rows:
        mods = [r["dropped_modality"].upper() for r in miss_rows]
        d_s = [r.get("disentangled_stress_auroc", float("nan")) for r in miss_rows]
        d_e = [r.get("disentangled_exertion_auroc", float("nan")) for r in miss_rows]
        xp = np.arange(len(mods))
        w = 0.36
        ax.bar(xp - w / 2, [0 if np.isnan(v) else v for v in d_s], width=w, color="#6A1B9A", label="Stress AUROC")
        ax.bar(xp + w / 2, [0 if np.isnan(v) else v for v in d_e], width=w, color="#1565C0", label="Exertion AUROC")
        ax.set_xticks(xp)
        ax.set_xticklabels(mods, fontsize=8)
        ax.set_ylim(0.0, 1.16)
        ax.set_ylabel("AUROC")
        ax.set_title("Missing-Modality Ablation")
        ax.legend(loc="upper right", ncol=2, fontsize=7.2)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig08_activity_shift_and_robustness")


def plot_fig09_ablation_comparison(abl_res: dict[str, Any], out_dir: Path) -> None:
    """Figure 9: Controlled LOSO ablation comparisons across metrics and disentanglement."""
    if not abl_res:
        return
    names = list(abl_res.keys())
    stress_auc = [abl_res[k]["stress_pooled"].get("auroc", float("nan")) for k in names]
    exert_auc = [abl_res[k]["exertion_pooled"].get("auroc", float("nan")) for k in names]
    ex_fpr = [abl_res[k]["confusion_analysis"].get("exercise_induced_stress_fpr", float("nan")) for k in names]
    hsics = [abl_res[k].get("test_oof_hsic", float("nan")) for k in names]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    yp = np.arange(len(names))

    axes[0].barh(yp, [0 if np.isnan(v) else v for v in stress_auc], color="#6A1B9A", alpha=0.88)
    axes[0].set_yticks(yp)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].set_xlim(0.4, 1.0)
    axes[0].set_xlabel("Stress AUROC")
    axes[0].set_title("Stress Detection (Higher Better)")
    axes[0].invert_yaxis()

    axes[1].barh(yp, [0 if np.isnan(v) else v * 100.0 for v in ex_fpr], color="#D84315", alpha=0.88)
    axes[1].set_yticks(yp)
    axes[1].set_yticklabels([""] * len(names))
    axes[1].set_xlabel("Exercise False Stress Rate (%)")
    axes[1].set_title("Exercise-Stress Confusion (Lower Better)")
    axes[1].invert_yaxis()

    axes[2].barh(yp, [0 if np.isnan(v) else v for v in hsics], color="#00695C", alpha=0.88)
    axes[2].set_yticks(yp)
    axes[2].set_yticklabels([""] * len(names))
    axes[2].set_xlabel("Test OOF nHSIC($z_{act}, z_{aff}$)")
    axes[2].set_title("Latent Dependence (Lower = More Independent)")
    axes[2].invert_yaxis()

    fig.suptitle("Ablation Study: Contribution of Residuals, HSIC, Adversaries, and Counterfactual Swapping", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig09_ablation_comparison")


def plot_fig10_calibration_and_interpretability(
    dataset: WindowedDataset,
    loso_res: dict[str, Any],
    rob_res: dict[str, Any],
    out_dir: Path,
) -> None:
    """Figure 10: Calibration curves, SHAP feature importance, and Transformer temporal attention."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    oof_preds = loso_res["oof_preds"]
    summaries = loso_res["summaries"]
    s_mask = dataset.y_stress >= 0

    # Panel A: Calibration reliability curve for Stress
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect Calibration")
    for m_name, col in [("xgb", "#FB8C00"), ("transformer", "#1E88E5"), ("disentangled_full", "#2E7D32")]:
        if m_name not in oof_preds or not np.any(s_mask):
            continue
        prob_true, prob_pred = calibration_curve(
            dataset.y_stress[s_mask], np.clip(oof_preds[m_name]["p_stress"][s_mask], 0, 1), n_bins=8
        )
        ece = summaries[m_name]["stress_pooled"].get("ece", float("nan"))
        ax.plot(prob_pred, prob_true, marker="o", lw=1.8, color=col, label=f"{m_name} (ECE={ece:.3f})")
    ax.set_xlabel("Predicted Probability $P(\\mathrm{Stress})$")
    ax.set_ylabel("Observed Fraction of Stress")
    ax.set_title("Stress Probability Calibration")
    ax.legend(fontsize=7.3)

    # Panel B: Top SHAP feature attributions for Disentangled Stress vs Exertion
    ax = axes[1]
    shap_info = rob_res.get("shap", {})
    if shap_info:
        fnames = np.array(shap_info["feature_names"])
        sv_s = np.array(shap_info["disentangled_stress_mean_abs_shap"])
        sv_e = np.array(shap_info["disentangled_exertion_mean_abs_shap"])
        top_k = np.argsort(sv_s + sv_e)[-10:]
        yp = np.arange(len(top_k))
        ax.barh(yp - 0.18, sv_s[top_k], height=0.35, color="#6A1B9A", label="Stress Head SHAP")
        ax.barh(yp + 0.18, sv_e[top_k], height=0.35, color="#1565C0", label="Exertion Head SHAP")
        ax.set_yticks(yp)
        ax.set_yticklabels(fnames[top_k], fontsize=7.2)
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_title("Top Disentangled Feature Attributions")
        ax.legend(fontsize=7.3)

    # Panel C: Temporal Transformer attention profile over 60s window
    ax = axes[2]
    attn = loso_res.get("attention_profiles", {})
    plotted_attn = False
    for cond, col in [("baseline", "#43A047"), ("stress", "#D81B60"), ("exertion", "#1E88E5")]:
        arr = attn.get(cond, [])
        if arr:
            t_sec = np.linspace(0.0, 60.0, len(arr))
            ax.plot(t_sec, arr, lw=1.8, color=col, label=cond.capitalize())
            plotted_attn = True
    if plotted_attn:
        ax.set_xlabel("Window Time (s)")
        ax.set_ylabel("Mean Attention Weight")
        ax.set_title("Temporal Attention Profile (60s)")
        ax.legend(fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "Attention available when\nTransformer baseline is enabled", ha="center", va="center")
        ax.set_title("Temporal Attention Profile")

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig10_calibration_and_interpretability")


def generate_all_ieee_figures(
    dataset: WindowedDataset,
    loso_res: dict[str, Any],
    abl_res: dict[str, Any],
    disent_res: dict[str, Any],
    shift_res: dict[str, Any],
    rob_res: dict[str, Any],
    causal_res: dict[str, Any],
    figures_dir: str | Path,
) -> list[str]:
    """Generate all 10 IEEE figures strictly from real experimental outputs."""
    _apply_ieee_style()
    out_dir = Path(figures_dir)

    plot_fig01_architecture(out_dir)
    plot_fig02_signal_comparisons(dataset, out_dir)
    plot_fig03_observed_vs_predicted(dataset, loso_res["oof_latents"], out_dir)
    plot_fig04_residual_distributions(dataset, loso_res["oof_latents"], out_dir)
    plot_fig05_confusion_matrices(dataset, loso_res, out_dir)
    plot_fig06_umap_latent_space(dataset, loso_res["oof_latents"], disent_res, out_dir)
    plot_fig07_causal_graphs(causal_res, out_dir)
    plot_fig08_activity_shift_and_robustness(shift_res, rob_res, out_dir)
    plot_fig09_ablation_comparison(abl_res, out_dir)
    plot_fig10_calibration_and_interpretability(dataset, loso_res, rob_res, out_dir)

    return sorted(p.name for p in out_dir.glob("*.png"))
