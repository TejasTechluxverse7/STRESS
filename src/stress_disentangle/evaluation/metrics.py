"""Independent metric calculations, calibration (ECE), bootstrap CIs, and effect sizes."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, ttest_rel, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from statsmodels.stats.multitest import multipletests


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_t) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_t))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_p >= lo) & (y_p <= hi)
        else:
            mask = (y_p >= lo) & (y_p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_t[mask]))
            conf = float(np.mean(y_p[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary classification, calibration, and confusion metrics."""
    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_hat = (y_p >= threshold).astype(np.int32)

    has_both = len(np.unique(y_t)) >= 2
    auroc = float(roc_auc_score(y_t, y_p)) if has_both else float("nan")
    auprc = float(average_precision_score(y_t, y_p)) if has_both else float("nan")
    cm = confusion_matrix(y_t, y_hat, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")

    return {
        "n_samples": float(len(y_t)),
        "pos_rate": float(np.mean(y_t)) if len(y_t) > 0 else float("nan"),
        "auroc": auroc,
        "auprc": auprc,
        "f1": float(f1_score(y_t, y_hat, zero_division=0)),
        "macro_f1": float(f1_score(y_t, y_hat, average="macro", zero_division=0)) if len(y_t) > 0 else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_hat)) if len(y_t) > 0 else float("nan"),
        "accuracy": float(accuracy_score(y_t, y_hat)) if len(y_t) > 0 else float("nan"),
        "sensitivity": sens,
        "specificity": spec,
        "fpr": fpr,
        "brier": float(brier_score_loss(y_t, y_p)) if len(y_t) > 0 else float("nan"),
        "ece": compute_ece(y_t, y_p, n_bins=10),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, R2, and Pearson correlation for exertion intensity."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if len(y_t) < 2:
        return {"n_samples": float(len(y_t)), "rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "pearson_r": float("nan")}
    r_val = float(pearsonr(y_t, y_p)[0]) if (np.std(y_t) > 1e-8 and np.std(y_p) > 1e-8) else 0.0
    return {
        "n_samples": float(len(y_t)),
        "rmse": float(np.sqrt(mean_squared_error(y_t, y_p))),
        "mae": float(mean_absolute_error(y_t, y_p)),
        "r2": float(r2_score(y_t, y_p)) if np.std(y_t) > 1e-8 else float("nan"),
        "pearson_r": r_val,
    }


def bootstrap_subject_ci(
    subject_values: list[float] | np.ndarray,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute subject-level mean, std, median, and percentile bootstrap confidence interval."""
    arr = np.asarray(subject_values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "std": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_subjects": 0}
    if len(arr) == 1:
        v = float(arr[0])
        return {"mean": v, "std": 0.0, "ci_low": v, "ci_high": v, "n_subjects": 1}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means[b] = float(np.mean(sample))
    alpha = (1.0 - ci_level) / 2.0
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "median": float(np.median(arr)),
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha)),
        "n_subjects": int(len(arr)),
    }


def cohens_d_paired(a: np.ndarray, b: np.ndarray) -> float:
    """Compute paired Cohen's d effect size (a - b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2:
        return float("nan")
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 1e-12 else 0.0


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Compute non-parametric Cliff's delta effect size in [-1, 1]."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    xa = xa[np.isfinite(xa)]
    xb = xb[np.isfinite(xb)]
    if len(xa) == 0 or len(xb) == 0:
        return float("nan")
    gt = np.sum(xa[:, None] > xb[None, :])
    lt = np.sum(xa[:, None] < xb[None, :])
    return float((gt - lt) / (len(xa) * len(xb)))


def paired_significance_test(
    values_model: np.ndarray,
    values_baseline: np.ndarray,
) -> dict[str, float]:
    """Paired Wilcoxon signed-rank test, paired t-test, Cohen's d, and Cliff's delta."""
    a = np.asarray(values_model, dtype=np.float64)
    b = np.asarray(values_baseline, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3:
        return {
            "n_pairs": float(len(a)),
            "mean_diff": float(np.mean(a - b)) if len(a) > 0 else float("nan"),
            "wilcoxon_p": float("nan"),
            "paired_t_p": float("nan"),
            "cohens_d": float("nan"),
            "cliffs_delta": float("nan"),
        }

    diff = a - b
    if np.all(np.abs(diff) < 1e-12):
        w_p = 1.0
        t_p = 1.0
    else:
        try:
            _, w_p = wilcoxon(a, b, zero_method="wilcox")
        except Exception:
            w_p = 1.0
        try:
            _, t_p = ttest_rel(a, b)
        except Exception:
            t_p = 1.0

    return {
        "n_pairs": float(len(a)),
        "mean_diff": float(np.mean(diff)),
        "wilcoxon_p": float(w_p),
        "paired_t_p": float(t_p),
        "cohens_d": cohens_d_paired(a, b),
        "cliffs_delta": cliffs_delta(a, b),
    }


def holm_bonferroni_correction(p_values: list[float] | np.ndarray) -> list[float]:
    """Apply Holm-Bonferroni step-down family-wise error correction preserving NaNs."""
    arr = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(arr, float("nan"))
    finite_idx = np.where(np.isfinite(arr))[0]
    if len(finite_idx) > 0:
        _, adj, _, _ = multipletests(arr[finite_idx], method="holm")
        out[finite_idx] = adj
    return out.tolist()


def paired_wilcoxon_holm(
    ref_values: np.ndarray,
    comparisons: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Run paired Wilcoxon signed-rank tests against multiple models with Holm correction."""
    raw_results: dict[str, dict[str, float]] = {}
    names = list(comparisons.keys())
    p_list: list[float] = []
    for name in names:
        res = paired_significance_test(ref_values, comparisons[name])
        raw_results[name] = res
        p_list.append(res["wilcoxon_p"])
    holm_ps = holm_bonferroni_correction(p_list)
    for name, ph in zip(names, holm_ps):
        raw_results[name]["wilcoxon_p_holm"] = float(ph)
    return raw_results

