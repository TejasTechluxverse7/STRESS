"""Unit tests for Upgrade 1 (Confound Audit), Upgrade 2 (Identifiability/Abstention), and Upgrade 3."""

from __future__ import annotations

import numpy as np
import torch

from stress_disentangle.evaluation.metrics import (
    compute_binary_metrics,
    holm_bonferroni_correction,
    paired_wilcoxon_holm,
)
from stress_disentangle.models.disentangled_model import CounterfactualDisentanglementNet
from stress_disentangle.models.shortcut_baselines import (
    ShortcutAuditModel,
    build_protocol_position_features,
)


def test_holm_bonferroni_and_macro_f1():
    p_adj = holm_bonferroni_correction([0.01, 0.04, 0.03, float("nan")])
    # Sorted valid p: 0.01 (*3 = 0.03), 0.03 (*2 = 0.06), 0.04 (*1 = 0.04 -> max(0.06, 0.04)=0.06)
    assert abs(p_adj[0] - 0.03) < 1e-8
    assert abs(p_adj[2] - 0.06) < 1e-8
    assert abs(p_adj[1] - 0.06) < 1e-8
    assert np.isnan(p_adj[3])

    m = compute_binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert abs(m["macro_f1"] - 1.0) < 1e-8

    rng = np.random.default_rng(0)
    ref = rng.normal(0.9, 0.02, size=12)
    comps = {"b1": rng.normal(0.5, 0.02, size=12), "b2": rng.normal(0.88, 0.02, size=12)}
    wh = paired_wilcoxon_holm(ref, comps)
    assert wh["b1"]["wilcoxon_p_holm"] < 0.01
    assert wh["b1"]["wilcoxon_p_holm"] >= wh["b1"]["wilcoxon_p"]


def test_shortcut_audit_models_no_subject_leakage():
    rng = np.random.default_rng(42)
    n_tr, n_te = 60, 20
    x_acc_tr = rng.normal(size=(n_tr, 6)).astype(np.float32)
    x_acc_te = rng.normal(size=(n_te, 6)).astype(np.float32)
    starts_tr = np.tile(np.arange(30) * 5.0, 2).astype(np.float32)
    starts_te = (np.arange(20) * 5.0).astype(np.float32)
    ds_tr = np.array(["wesad"] * 30 + ["ppg_dalia"] * 30, dtype=object)
    ds_te = np.array(["wesad"] * 10 + ["ppg_dalia"] * 10, dtype=object)
    sub_tr = np.array(["wesad_S1"] * 30 + ["dalia_S1"] * 30, dtype=object)
    sub_te = np.array(["wesad_TEST"] * 10 + ["dalia_TEST"] * 10, dtype=object)
    ys_tr = np.array([0] * 15 + [1] * 15 + [-1] * 30, dtype=np.int32)
    ye_tr = np.array([0] * 30 + [0] * 15 + [1] * 15, dtype=np.int32)

    pos = build_protocol_position_features(starts_tr, sub_tr)
    assert pos.shape == (n_tr, 2)
    assert np.min(pos[:, 1]) >= 0.0 and np.max(pos[:, 1]) <= 1.0

    # Subject-ID shortcut under LOSO must output constant training-prior for unseen subjects
    sc_id = ShortcutAuditModel("subject_id", seed=42).fit(x_acc_tr, starts_tr, ds_tr, sub_tr, ys_tr, ye_tr)
    pr_id = sc_id.predict(x_acc_te, starts_te, ds_te, sub_te)
    assert np.allclose(pr_id.p_stress, pr_id.p_stress[0])

    for st in ("protocol_position", "dataset_id", "acc_only", "all_confounds"):
        sc = ShortcutAuditModel(st, seed=42).fit(x_acc_tr, starts_tr, ds_tr, sub_tr, ys_tr, ye_tr)
        pr = sc.predict(x_acc_te, starts_te, ds_te, sub_te)
        assert pr.p_stress.shape == (n_te,)
        assert np.all((pr.p_stress >= 0.0) & (pr.p_stress <= 1.0))


def test_detectability_drops_with_exertion_masking():
    torch.manual_seed(0)
    net = CounterfactualDisentanglementNet(act_dim=8, phys_dim=16, res_dim=6, z_act_dim=8, z_aff_dim=8, hidden_dim=32)
    net.base_sigma_phys.fill_(0.5)
    net.eval()

    z_act = torch.zeros(10, 8)
    z_aff = torch.zeros(10, 8)
    p_s = torch.full((10,), 0.9)

    intens_low = torch.full((10,), 0.02)
    var_low = torch.full((10, 6), 0.25)
    det_low, _, mask_low = net.compute_detectability(z_act, z_aff, p_s, intens_low, var_low)

    intens_high = torch.full((10,), 0.85)
    var_high = torch.full((10, 6), 2.50)
    det_high, _, mask_high = net.compute_detectability(z_act, z_aff, p_s, intens_high, var_high)

    assert torch.all(mask_high < mask_low)
    assert torch.all(det_high < det_low)
    assert torch.all((det_low >= 0.0) & (det_low <= 1.0))
    assert torch.all((det_high >= 0.0) & (det_high <= 1.0))
