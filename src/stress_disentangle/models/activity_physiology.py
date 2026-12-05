"""Activity-conditioned physiological predictor with heteroscedastic uncertainty estimation."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class HeteroscedasticPhysioNet(nn.Module):
    """Predicts E[y_phys | x_activity] and epistemic/aleatoric variance sigma^2(x_activity)."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dims: tuple[int, ...] = (64, 64), min_var: float = 0.05) -> None:
        super().__init__()
        self.min_var = min_var
        layers: list[nn.Module] = []
        d = in_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.15)])
            d = h
        self.backbone = nn.Sequential(*layers)
        self.mu_head = nn.Linear(d, out_dim)
        self.log_var_head = nn.Linear(d, out_dim)

    def forward(self, x_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x_act)
        mu = self.mu_head(h)
        var = F.softplus(self.log_var_head(h)) + self.min_var
        return mu, var


class ActivityPhysiologyPredictor:
    """Learns normal physiological responses to physical activity strictly on non-stress data."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        cfg: dict[str, Any],
        device: torch.device | None = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.device = device or torch.device("cpu")
        self.seed = seed
        ap_cfg = cfg["models"]["activity_physiology"]
        hidden = tuple(int(h) for h in ap_cfg.get("hidden_dims", [64, 64]))
        min_var = float(ap_cfg.get("min_var", 0.05))
        torch.manual_seed(seed)
        self.net = HeteroscedasticPhysioNet(in_dim, out_dim, hidden_dims=hidden, min_var=min_var).to(
            self.device
        )

    def fit(self, X_act_nonstress: np.ndarray, Y_phys_nonstress: np.ndarray) -> list[float]:
        """Train via Gaussian heteroscedastic negative log-likelihood on non-stress training data."""
        ap_cfg = self.cfg["models"]["activity_physiology"]
        epochs = int(ap_cfg.get("epochs", 30))
        bs = int(ap_cfg.get("batch_size", 512))
        lr = float(ap_cfg.get("lr", 3e-3))
        wd = float(ap_cfg.get("weight_decay", 1e-4))

        xa_all = torch.from_numpy(X_act_nonstress).float().to(self.device)
        yp_all = torch.from_numpy(Y_phys_nonstress).float().to(self.device)
        n = xa_all.size(0)
        g = torch.Generator()
        g.manual_seed(self.seed)

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=wd)
        losses: list[float] = []
        self.net.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g).to(self.device)
            ep_loss = 0.0
            nb = 0
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                xa = xa_all[idx]
                yp = yp_all[idx]
                mu, var = self.net(xa)
                nll = 0.5 * (((yp - mu) ** 2) / var + torch.log(var))
                loss = torch.mean(nll)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
            losses.append(ep_loss / max(nb, 1))
        return losses

    @torch.no_grad()
    def predict(self, X_act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predicted (mu_phys, var_phys) for given activity inputs."""
        self.net.eval()
        xa = torch.from_numpy(X_act).float().to(self.device)
        mu, var = self.net(xa)
        return mu.cpu().numpy().astype(np.float32), var.cpu().numpy().astype(np.float32)
