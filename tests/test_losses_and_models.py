"""Unit tests for HSIC, GRL gradients, Frechet bounds, residuals, and counterfactual swaps."""

from __future__ import annotations

import numpy as np
import torch

from stress_disentangle.config import load_config
from stress_disentangle.models.activity_physiology import ActivityPhysiologyPredictor
from stress_disentangle.models.counterfactual import compute_counterfactual_losses
from stress_disentangle.models.disentangled_model import CounterfactualDisentanglementNet
from stress_disentangle.models.losses import GradientReversalLayer, normalized_hsic_rbf
from stress_disentangle.models.residuals import compute_physiological_residuals


def test_normalized_hsic_independence_and_scale_invariance():
    torch.manual_seed(0)
    z_a = torch.randn(256, 8)
    z_b_indep = torch.randn(256, 8)
    z_b_dep = torch.cat([z_a[:, :4] ** 2, z_a[:, 4:]], dim=1)

    hsic_indep = normalized_hsic_rbf(z_a, z_b_indep).item()
    hsic_dep = normalized_hsic_rbf(z_a, z_b_dep).item()
    hsic_self = normalized_hsic_rbf(z_a, z_a * 50.0).item()

    assert hsic_indep < 0.08
    assert hsic_dep > 0.35
    assert abs(hsic_self - 1.0) < 1e-4


def test_grl_reverses_gradient_sign():
    grl = GradientReversalLayer(lambda_val=0.75)
    x = torch.tensor([[1.0, -2.0, 3.0]], requires_grad=True)
    y = grl(x)
    assert torch.allclose(y, x)
    loss = (y * torch.tensor([[2.0, 4.0, -1.0]])).sum()
    loss.backward()
    expected = -0.75 * torch.tensor([[2.0, 4.0, -1.0]])
    assert torch.allclose(x.grad, expected)


def test_frechet_bounds_and_counterfactual_backward():
    torch.manual_seed(42)
    net = CounterfactualDisentanglementNet(act_dim=10, phys_dim=20, res_dim=6, z_act_dim=8, z_aff_dim=8, hidden_dim=32)
    B = 16
    xa = torch.randn(B, 10)
    xp = torch.randn(B, 20)
    rp = torch.randn(B, 6)
    out = net(xa, xp, rp)

    p_s, p_e, p_j = out["p_stress"], out["p_exertion"], out["p_joint"]
    lower = torch.clamp(p_s + p_e - 1.0, min=0.0)
    upper = torch.minimum(p_s, p_e)
    assert torch.all(p_j >= lower - 1e-6)
    assert torch.all(p_j <= upper + 1e-6)

    mu = torch.zeros(B, 6)
    var = torch.ones(B, 6)
    ys = torch.randint(0, 2, (B,))
    ye = torch.randint(0, 2, (B,))
    yi = torch.rand(B)
    idx_tgt = torch.arange(6)

    cf = compute_counterfactual_losses(
        net, out["z_activity"], out["z_affect"], xa, mu, var, ys, ye, yi, idx_tgt
    )
    total = cf["cf_consistency"] + cf["cf_joint"]
    total.backward()
    assert any(p.grad is not None and torch.norm(p.grad) > 0 for p in net.parameters())


def test_activity_physiology_residuals():
    cfg = load_config()
    cfg["models"]["activity_physiology"]["epochs"] = 25
    rng = np.random.default_rng(1)
    # Normal relation: y_phys = 2.0 * x_act + noise
    xa = rng.normal(0.0, 1.0, size=(200, 3)).astype(np.float32)
    yp = (2.0 * xa[:, :2] + 0.1 * rng.normal(size=(200, 2))).astype(np.float32)
    ap = ActivityPhysiologyPredictor(3, 2, cfg, seed=1)
    ap.fit(xa, yp)
    mu, var = ap.predict(xa)

    r_norm, _ = compute_physiological_residuals(yp, mu, var)
    assert float(np.mean(np.abs(r_norm))) < 1.5

    # Stress-like excess arousal (+3.0 above activity expectation)
    r_stress, sum_stress = compute_physiological_residuals(yp + 3.0, mu, var)
    assert float(np.mean(r_stress)) > 2.0
    assert float(np.mean(sum_stress["residual_l2_excess"])) > 2.0
