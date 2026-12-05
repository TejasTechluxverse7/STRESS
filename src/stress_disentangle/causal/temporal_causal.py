"""Temporal causal discovery via multi-subject PCMCI (PC1 + MCI + BH-FDR) and Transfer Entropy."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

import numpy as np
from scipy.stats import t as student_t
from statsmodels.stats.multitest import multipletests


@dataclass
class CausalEdge:
    """Directed lagged causal edge i(t - lag) -> j(t)."""

    source: str
    target: str
    lag: int
    statistic: float
    p_value: float
    q_value: float
    significant: bool


def _partial_corr_test(
    x: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute partial Pearson correlation r(x, y | Z) and two-sided Student-t p-value."""
    n = len(x)
    if Z is not None and Z.shape[1] > 0:
        # Add intercept column for numerical stability
        A = np.column_stack([np.ones(n, dtype=np.float64), Z])
        bx, _, _, _ = np.linalg.lstsq(A, x, rcond=None)
        by, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        rx = x - A @ bx
        ry = y - A @ by
        df = n - Z.shape[1] - 2
    else:
        rx = x - np.mean(x)
        ry = y - np.mean(y)
        df = n - 2

    if df <= 2:
        return 0.0, 1.0
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    if denom < 1e-12:
        return 0.0, 1.0
    r = float(np.clip(np.sum(rx * ry) / denom, -0.999999, 0.999999))
    t_stat = r * np.sqrt(df / max(1.0 - r * r, 1e-12))
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=df))
    return r, p_val


def _build_panel_lag_design(
    series_list: Sequence[np.ndarray],
    max_lag: int,
) -> tuple[np.ndarray, int]:
    """Stack multi-subject trajectories into lagged aligned segments without cross-subject bleed.

    Returns:
        lagged_tensor: shape (N_valid, max_lag + 1, V) where axis 1 index tau is X_{t - tau}
        n_vars: V
    """
    blocks = []
    n_vars = series_list[0].shape[1]
    for arr in series_list:
        arr = np.asarray(arr, dtype=np.float64)
        if len(arr) <= max_lag + 4:
            continue
        # Z-score within each contiguous segment to prevent level artifacts across subjects
        mu = np.mean(arr, axis=0, keepdims=True)
        sd = np.std(arr, axis=0, keepdims=True)
        # Skip flat segments only partially; preserve variation
        sd = np.where(sd < 1e-8, 1.0, sd)
        arr_z = (arr - mu) / sd

        T = len(arr_z)
        n_eff = T - max_lag
        blk = np.empty((n_eff, max_lag + 1, n_vars), dtype=np.float64)
        for tau in range(max_lag + 1):
            blk[:, tau, :] = arr_z[max_lag - tau : T - tau, :]
        blocks.append(blk)

    if not blocks:
        return np.empty((0, max_lag + 1, n_vars), dtype=np.float64), n_vars
    return np.concatenate(blocks, axis=0), n_vars


def run_pcmci_panel(
    series_list: Sequence[np.ndarray],
    var_names: list[str],
    max_lag: int = 6,
    alpha_pc1: float = 0.10,
    alpha_fdr: float = 0.05,
    max_cond_set: int = 4,
) -> list[CausalEdge]:
    """Run two-stage PCMCI (PC1 parent discovery + Momentary Conditional Independence + FDR).

    Follows Runge et al. (2019) using partial correlation conditional independence tests
    across panel segments without crossing segment boundaries.
    """
    lagged, n_vars = _build_panel_lag_design(series_list, max_lag=max_lag)
    if lagged.shape[0] < max(25, max_lag + 10):
        return []

    # Candidate parents P(j) = {(i, tau) : 1 <= tau <= max_lag}
    parents: dict[int, list[tuple[int, int]]] = {}
    for j in range(n_vars):
        y = lagged[:, 0, j]
        cand = [(i, tau) for i in range(n_vars) for tau in range(1, max_lag + 1)]
        # Initial marginal screen sorted by |r| descending (PC1 order)
        scores: dict[tuple[int, int], float] = {}
        kept = []
        for i, tau in cand:
            r, p = _partial_corr_test(lagged[:, tau, i], y, None)
            scores[(i, tau)] = abs(r)
            if p <= alpha_pc1:
                kept.append((i, tau))
        kept.sort(key=lambda k: scores[k], reverse=True)

        # Iterative PC1 pruning up to conditioning set size p_size
        p_size = 1
        while p_size <= min(max_cond_set, len(kept) - 1):
            next_kept = []
            for edge in kept:
                others = [o for o in kept if o != edge]
                if len(others) < p_size:
                    next_kept.append(edge)
                    continue
                x = lagged[:, edge[1], edge[0]]
                pruned = False
                # Test against combinations of top strongest parents (bounded for exact tractability)
                top_others = others[: min(len(others), 8)]
                for subset in combinations(top_others, p_size):
                    Z = np.column_stack([lagged[:, s_tau, s_i] for s_i, s_tau in subset])
                    r, p = _partial_corr_test(x, y, Z)
                    if p > alpha_pc1:
                        pruned = True
                        break
                if not pruned:
                    next_kept.append(edge)
            kept = next_kept
            p_size += 1
        parents[j] = kept

    # Stage 2: MCI tests on stacked tensor with extra lag room up to 2*max_lag
    lagged2, _ = _build_panel_lag_design(series_list, max_lag=2 * max_lag)
    if lagged2.shape[0] < 20:
        lagged2 = lagged
        max_avail_lag = max_lag
    else:
        max_avail_lag = 2 * max_lag

    raw_edges: list[tuple[int, int, int, float, float]] = []
    for j in range(n_vars):
        y = lagged2[:, 0, j]
        p_j = parents[j]
        for i in range(n_vars):
            for tau in range(1, max_lag + 1):
                x = lagged2[:, tau, i]
                # Conditioning set: P(j) \ {(i, tau)} union shifted P(i)
                cond_nodes: list[tuple[int, int]] = [
                    (pi, pt) for (pi, pt) in p_j if not (pi == i and pt == tau)
                ]
                for si, stau in parents[i]:
                    shifted = tau + stau
                    if shifted <= max_avail_lag and (si, shifted) not in cond_nodes:
                        cond_nodes.append((si, shifted))
                if cond_nodes:
                    # Cap conditioning set size below n_samples - 10 to preserve degrees of freedom
                    cond_nodes = cond_nodes[: min(len(cond_nodes), max(1, lagged2.shape[0] // 5))]
                    Z = np.column_stack([lagged2[:, ct, ci] for ci, ct in cond_nodes])
                else:
                    Z = None
                r_mci, p_mci = _partial_corr_test(x, y, Z)
                raw_edges.append((i, j, tau, r_mci, p_mci))

    p_vals = np.array([e[4] for e in raw_edges], dtype=np.float64)
    sig_mask, q_vals, _, _ = multipletests(p_vals, alpha=alpha_fdr, method="fdr_bh")

    results: list[CausalEdge] = []
    for idx, (i, j, tau, r_mci, p_mci) in enumerate(raw_edges):
        results.append(
            CausalEdge(
                source=var_names[i],
                target=var_names[j],
                lag=tau,
                statistic=float(r_mci),
                p_value=float(p_mci),
                q_value=float(q_vals[idx]),
                significant=bool(sig_mask[idx]),
            )
        )
    return results


def _gaussian_te_from_panel(
    lagged: np.ndarray,
    src_idx: int,
    tgt_idx: int,
    lag: int,
) -> float:
    """Linear-Gaussian Transfer Entropy TE(X -> Y at lag): 0.5 * log(Var(Y_t|Y_{t-1}) / Var(Y_t|Y_{t-1}, X_{t-lag})) (nats)."""
    y_t = lagged[:, 0, tgt_idx]
    y_past = lagged[:, 1, tgt_idx : tgt_idx + 1]
    x_past = lagged[:, lag, src_idx : src_idx + 1]

    # Residual variance conditioned on Y_{t-1}
    A_red = np.column_stack([np.ones(len(y_t)), y_past])
    b_red, _, _, _ = np.linalg.lstsq(A_red, y_t, rcond=None)
    var_red = float(np.var(y_t - A_red @ b_red)) + 1e-12

    # Residual variance conditioned on (Y_{t-1}, X_{t-lag})
    A_full = np.column_stack([np.ones(len(y_t)), y_past, x_past])
    b_full, _, _, _ = np.linalg.lstsq(A_full, y_t, rcond=None)
    var_full = float(np.var(y_t - A_full @ b_full)) + 1e-12

    te = 0.5 * float(np.log(max(var_red / var_full, 1.0)))
    return max(0.0, te)


def compute_transfer_entropy_matrix(
    series_list: Sequence[np.ndarray],
    var_names: list[str],
    lag: int = 1,
    n_surrogates: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise Transfer Entropy matrix TE[src, tgt] (nats) and surrogate p-values."""
    lagged, n_vars = _build_panel_lag_design(series_list, max_lag=max(lag, 1))
    te_mat = np.zeros((n_vars, n_vars), dtype=np.float64)
    p_mat = np.ones((n_vars, n_vars), dtype=np.float64)
    if lagged.shape[0] < 20:
        return te_mat, p_mat

    rng = np.random.default_rng(seed)
    n_rows = lagged.shape[0]

    for i in range(n_vars):
        for j in range(n_vars):
            if i == j:
                continue
            te_obs = _gaussian_te_from_panel(lagged, i, j, lag=lag)
            te_mat[i, j] = te_obs

            if n_surrogates > 0 and te_obs > 0.0:
                exceed = 0
                orig_x = lagged[:, lag, i].copy()
                # Circular block shifts preserve source autocorrelation while breaking causal coupling
                shifts = rng.integers(low=max(5, lag + 2), high=max(6, n_rows - 5), size=n_surrogates)
                for sh in shifts:
                    lagged_perm = lagged.copy()
                    lagged_perm[:, lag, i] = np.roll(orig_x, int(sh))
                    te_surr = _gaussian_te_from_panel(lagged_perm, i, j, lag=lag)
                    if te_surr >= te_obs:
                        exceed += 1
                p_mat[i, j] = float((exceed + 1.0) / (n_surrogates + 1.0))

    return te_mat, p_mat
