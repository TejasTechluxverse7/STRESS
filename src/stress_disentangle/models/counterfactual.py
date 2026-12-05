"""Counterfactual latent swapping and cycle-consistency regularization."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_counterfactual_permutation(
    y_stress: torch.Tensor,
    y_exertion: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Build batch permutation pairing stress/affect states with diverse activity states."""
    b = y_stress.size(0)
    if b <= 1:
        return torch.arange(b, device=y_stress.device)
    perm = torch.randperm(b, generator=generator, device="cpu").to(y_stress.device)
    # Shift any self-matches so counterfactual swaps always mix distinct samples
    self_mask = perm == torch.arange(b, device=y_stress.device)
    if torch.any(self_mask):
        perm = torch.roll(perm, shifts=1)
    return perm


def compute_counterfactual_losses(
    model: nn.Module,
    z_act: torch.Tensor,
    z_aff: torch.Tensor,
    x_act: torch.Tensor,
    mu_phys: torch.Tensor,
    var_phys: torch.Tensor,
    y_stress: torch.Tensor,
    y_exertion: torch.Tensor,
    y_intensity: torch.Tensor,
    phys_target_indices: torch.Tensor,
    use_residuals: bool = True,
    perm: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Perform counterfactual latent swap (z_activity^j, z_affect^i) and compute losses.

    1. Decode counterfactual physiological vector x_phys_cf = D(z_act[perm], z_aff)
    2. Compute counterfactual activity-adjusted residual r_cf using activity[perm]
    3. Re-encode through encoders E_act, E_aff -> (z_act_cf, z_aff_cf)
    4. Enforce latent cycle consistency, label invariance under activity/affect swap,
       and counterfactual mixed-condition joint probability consistency.
    """
    if perm is None:
        perm = build_counterfactual_permutation(y_stress, y_exertion)

    z_act_swap = z_act[perm]
    x_act_swap = x_act[perm]
    mu_swap = mu_phys[perm]
    var_swap = var_phys[perm]

    x_phys_cf = model.decode_physiology(z_act_swap, z_aff)
    y_phys_cf = x_phys_cf[:, phys_target_indices]
    if use_residuals:
        r_cf = torch.clamp((y_phys_cf - mu_swap) / torch.sqrt(var_swap + 1e-4), -8.0, 8.0)
    else:
        r_cf = torch.zeros_like(y_phys_cf)

    z_act_cf, z_aff_cf = model.encode(x_act_swap, x_phys_cf, r_cf)

    # 1. Cycle consistency in disentangled latent space
    loss_cycle = F.mse_loss(z_act_cf, z_act_swap.detach()) + F.mse_loss(
        z_aff_cf, z_aff.detach()
    )

    # 2. Label invariance under counterfactual swapping
    out_cf = model.predict_from_latents(z_act_cf, z_aff_cf)
    loss_inv = torch.tensor(0.0, device=z_act.device)

    ms = y_stress >= 0
    if torch.any(ms):
        loss_inv = loss_inv + F.binary_cross_entropy_with_logits(
            out_cf["logit_stress"][ms], y_stress[ms].float()
        )

    y_ex_swap = y_exertion[perm]
    me = y_ex_swap >= 0
    if torch.any(me):
        loss_inv = loss_inv + F.binary_cross_entropy_with_logits(
            out_cf["logit_exertion"][me], y_ex_swap[me].float()
        )

    y_int_swap = y_intensity[perm]
    mi = y_int_swap >= 0.0
    if torch.any(mi):
        loss_inv = loss_inv + 0.5 * F.smooth_l1_loss(out_cf["intensity"][mi], y_int_swap[mi])

    # 3. Synthetic mixed-condition joint probability supervision (strictly training-only)
    out_swap = model.predict_from_latents(z_act_swap, z_aff)
    m_both = (y_stress >= 0) & (y_ex_swap >= 0)
    if torch.any(m_both):
        y_joint_cf = (y_stress[m_both] * y_ex_swap[m_both]).float()
        p_j = torch.clamp(out_swap["p_joint"][m_both], 1e-5, 1.0 - 1e-5)
        loss_joint_cf = F.binary_cross_entropy(p_j, y_joint_cf)
    else:
        loss_joint_cf = torch.tensor(0.0, device=z_act.device)

    return {
        "cf_consistency": loss_cycle + loss_inv,
        "cf_cycle": loss_cycle,
        "cf_invariance": loss_inv,
        "cf_joint": loss_joint_cf,
    }
