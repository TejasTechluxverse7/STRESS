"""Unit tests verifying PCMCI and Transfer Entropy causal recovery on known VAR(2) ground truth."""

from __future__ import annotations

import numpy as np

from stress_disentangle.causal.temporal_causal import (
    compute_transfer_entropy_matrix,
    run_pcmci_panel,
)


def _simulate_var2(n_steps: int = 350, seed: int = 123) -> np.ndarray:
    """Simulate 3-variable VAR(2) with ground truth: X0(t-1) -> X1(t), X1(t-2) -> X2(t)."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n_steps, 3), dtype=np.float64)
    eps = rng.normal(0.0, 0.4, size=(n_steps, 3))
    for t in range(2, n_steps):
        X[t, 0] = 0.5 * X[t - 1, 0] + eps[t, 0]
        X[t, 1] = 0.3 * X[t - 1, 1] + 0.75 * X[t - 1, 0] + eps[t, 1]
        X[t, 2] = 0.3 * X[t - 1, 2] + 0.70 * X[t - 2, 1] + eps[t, 2]
    return X


def test_pcmci_and_transfer_entropy_recover_ground_truth():
    series = [_simulate_var2(300, seed=10), _simulate_var2(300, seed=20)]
    names = ["X0", "X1", "X2"]

    edges = run_pcmci_panel(series, names, max_lag=3, alpha_pc1=0.05, alpha_fdr=0.05)
    sig_set = {(e.source, e.target, e.lag) for e in edges if e.significant}

    assert ("X0", "X1", 1) in sig_set
    assert ("X1", "X2", 2) in sig_set
    # Reverse spurious edges must NOT appear
    assert ("X2", "X0", 1) not in sig_set
    assert ("X1", "X0", 1) not in sig_set

    te_mat, p_mat = compute_transfer_entropy_matrix(series, names, lag=1, n_surrogates=80, seed=42)
    assert te_mat[0, 1] > te_mat[1, 0] * 3.0
    assert p_mat[0, 1] <= 0.05
