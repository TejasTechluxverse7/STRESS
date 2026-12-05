"""Disentanglement loss functions: normalized RBF-HSIC and Gradient Reversal Layer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_val: float) -> torch.Tensor:
        ctx.lambda_val = float(lambda_val)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_val * grad_output, None


class GradientReversalLayer(nn.Module):
    """Reverses gradient sign during backpropagation for domain/attribute invariance."""

    def __init__(self, lambda_val: float = 1.0) -> None:
        super().__init__()
        self.lambda_val = float(lambda_val)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFn.apply(x, self.lambda_val)


def _rbf_kernel_centered(z: torch.Tensor, sigma: float | None = None) -> torch.Tensor:
    """Compute doubly-centered RBF Gram matrix H K H in O(N^2) without explicit H."""
    sq_dists = torch.cdist(z, z, p=2.0).pow(2)
    if sigma is None:
        with torch.no_grad():
            n = z.size(0)
            if n > 1:
                # Mean pairwise squared distance (O(N^2) without O(N^2 log N) sort overhead)
                mean_sq = sq_dists.sum() / float(n * (n - 1))
                bw_sq = torch.clamp(mean_sq, min=0.05)
            else:
                bw_sq = torch.tensor(1.0, device=z.device)
    else:
        bw_sq = torch.tensor(max(float(sigma) ** 2, 1e-4), device=z.device, dtype=z.dtype)

    K = torch.exp(-sq_dists / (2.0 * bw_sq))
    row_mean = K.mean(dim=1, keepdim=True)
    col_mean = K.mean(dim=0, keepdim=True)
    grand_mean = K.mean()
    return K - row_mean - col_mean + grand_mean


def normalized_hsic_rbf(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    sigma: float | None = None,
    eps: float = 1e-8,
    max_samples: int = 256,
) -> torch.Tensor:
    """Scale-invariant Normalized RBF-HSIC (Centered Kernel Alignment) in [0, 1].

    Equals 0 iff z_a and z_b are statistically independent under characteristic RBF kernels,
    and is immune to trivial latent norm shrinkage.
    """
    if z_a.size(0) < 4:
        return torch.tensor(0.0, device=z_a.device, dtype=z_a.dtype)
    if max_samples > 0 and z_a.size(0) > max_samples:
        z_a = z_a[:max_samples]
        z_b = z_b[:max_samples]
    Kc_a = _rbf_kernel_centered(z_a, sigma=sigma)
    Kc_b = _rbf_kernel_centered(z_b, sigma=sigma)
    hsic_ab = torch.sum(Kc_a * Kc_b)
    norm_a = torch.sum(Kc_a * Kc_a)
    norm_b = torch.sum(Kc_b * Kc_b)
    return torch.clamp(hsic_ab / torch.sqrt(norm_a * norm_b + eps), min=0.0, max=1.0)


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute binary cross-entropy loss restricted to valid labeled elements."""
    if not torch.any(mask):
        return torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(
        logits[mask], targets[mask].float(), pos_weight=pos_weight
    )
