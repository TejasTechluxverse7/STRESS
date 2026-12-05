"""Disentangled latent encoder (z_activity, z_affect) with HSIC, GRL, and counterfactual training."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .counterfactual import build_counterfactual_permutation, compute_counterfactual_losses
from .losses import GradientReversalLayer, masked_bce_with_logits, normalized_hsic_rbf


class CounterfactualDisentanglementNet(nn.Module):
    """Dual-latent disentangled architecture separating physical exertion from psychological stress."""

    def __init__(
        self,
        act_dim: int,
        phys_dim: int,
        res_dim: int,
        z_act_dim: int = 16,
        z_aff_dim: int = 16,
        hidden_dim: int = 96,
        grl_lambda: float = 1.0,
    ) -> None:
        super().__init__()
        self.act_dim = act_dim
        self.phys_dim = phys_dim
        self.res_dim = res_dim
        self.z_act_dim = z_act_dim
        self.z_aff_dim = z_aff_dim

        # Activity latent encoder: sees kinematic ACC + physiological channels
        self.act_encoder = nn.Sequential(
            nn.Linear(act_dim + phys_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, z_act_dim),
            nn.LayerNorm(z_act_dim),
        )

        # Affect latent encoder: sees activity-adjusted residuals + physiological channels (NO direct raw ACC)
        self.aff_encoder = nn.Sequential(
            nn.Linear(res_dim + phys_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, z_aff_dim),
            nn.LayerNorm(z_aff_dim),
        )

        # Decoder reconstructing physiological feature vector from (z_activity, z_affect)
        self.decoder = nn.Sequential(
            nn.Linear(z_act_dim + z_aff_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, phys_dim),
        )

        # Task heads
        self.exertion_head = nn.Sequential(
            nn.Linear(z_act_dim, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.intensity_head = nn.Sequential(
            nn.Linear(z_act_dim, 32), nn.GELU(), nn.Linear(32, 1), nn.Sigmoid()
        )
        self.stress_head = nn.Sequential(
            nn.Linear(z_aff_dim, 32), nn.GELU(), nn.Linear(32, 1)
        )
        # Frechet-Hoeffding coherent joint interaction gate
        self.joint_gate = nn.Sequential(
            nn.Linear(z_act_dim + z_aff_dim, 32), nn.GELU(), nn.Linear(32, 1)
        )

        # Adversarial disentanglement heads via Gradient Reversal Layer
        self.grl = GradientReversalLayer(lambda_val=grl_lambda)
        self.adv_exert_from_aff = nn.Sequential(
            nn.Linear(z_aff_dim, 32), nn.GELU(), nn.Linear(32, 2)  # [exert_logit, intensity]
        )
        self.adv_stress_from_act = nn.Sequential(
            nn.Linear(z_act_dim, 32), nn.GELU(), nn.Linear(32, 1)
        )
        self.adv_domain_from_aff = nn.Sequential(
            nn.Linear(z_aff_dim, 32), nn.GELU(), nn.Linear(32, 1)
        )

        # Upgrade 2: Identifiability / Detectability Head (detached inputs so task latents stay pure)
        self.identifiability_head = nn.Sequential(
            nn.Linear(z_act_dim + z_aff_dim + 3, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.register_buffer("base_sigma_phys", torch.tensor(1.0, dtype=torch.float32))

    def encode(
        self, x_act: torch.Tensor, x_phys: torch.Tensor, r_phys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_act = self.act_encoder(torch.cat([x_act, x_phys], dim=-1))
        z_aff = self.aff_encoder(torch.cat([r_phys, x_phys], dim=-1))
        return z_act, z_aff

    def decode_physiology(self, z_act: torch.Tensor, z_aff: torch.Tensor) -> torch.Tensor:
        return self.decoder(torch.cat([z_act, z_aff], dim=-1))

    def predict_from_latents(
        self, z_act: torch.Tensor, z_aff: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        logit_e = self.exertion_head(z_act).squeeze(-1)
        logit_s = self.stress_head(z_aff).squeeze(-1)
        p_e = torch.sigmoid(logit_e)
        p_s = torch.sigmoid(logit_s)
        intens = self.intensity_head(z_act).squeeze(-1)

        # Enforce exact Frechet-Hoeffding probability bounds for P(S=1, E=1)
        lower = torch.clamp(p_s + p_e - 1.0, min=0.0)
        upper = torch.minimum(p_s, p_e)
        alpha = torch.sigmoid(self.joint_gate(torch.cat([z_act, z_aff], dim=-1)).squeeze(-1))
        p_joint = lower + (upper - lower) * alpha

        return {
            "logit_stress": logit_s,
            "logit_exertion": logit_e,
            "p_stress": p_s,
            "p_exertion": p_e,
            "p_joint": p_joint,
            "intensity": intens,
        }

    def compute_detectability(
        self,
        z_act: torch.Tensor,
        z_aff: torch.Tensor,
        p_stress: torch.Tensor,
        intens: torch.Tensor,
        var_phys: torch.Tensor | None = None,
        alpha_var: float = 0.75,
        alpha_int: float = 1.60,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Estimate stress identifiability / detectability in [0, 1].

        Combines calibrated correctness confidence from detached latents with
        exertion-masking attenuation driven by predicted activity physiological
        uncertainty sigma(a) and exertion intensity.
        """
        if var_phys is None:
            sigma_mean = torch.ones_like(p_stress) * self.base_sigma_phys
        else:
            sigma_mean = torch.sqrt(torch.mean(var_phys, dim=-1) + 1e-4)

        log_sig = torch.log(sigma_mean + 1e-4).unsqueeze(-1)
        margin_u = (4.0 * p_stress * (1.0 - p_stress)).detach().unsqueeze(-1)
        det_in = torch.cat(
            [z_act.detach(), z_aff.detach(), log_sig.detach(), intens.detach().unsqueeze(-1), margin_u],
            dim=-1,
        )
        logit_det = self.identifiability_head(det_in).squeeze(-1)
        c_conf = torch.sigmoid(logit_det)

        excess_sigma = torch.clamp(sigma_mean - self.base_sigma_phys, min=0.0).detach()
        masking = torch.exp(-alpha_var * excess_sigma - alpha_int * torch.clamp(intens.detach(), min=0.0))
        detectability = torch.clamp(c_conf * masking, min=0.0, max=1.0)
        return detectability, logit_det, masking

    def forward(
        self,
        x_act: torch.Tensor,
        x_phys: torch.Tensor,
        r_phys: torch.Tensor,
        var_phys: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_act, z_aff = self.encode(x_act, x_phys, r_phys)
        preds = self.predict_from_latents(z_act, z_aff)
        x_phys_hat = self.decode_physiology(z_act, z_aff)
        detectability, logit_det, masking = self.compute_detectability(
            z_act, z_aff, preds["p_stress"], preds["intensity"], var_phys=var_phys
        )

        adv_aff = self.adv_exert_from_aff(self.grl(z_aff))
        adv_act_stress = self.adv_stress_from_act(self.grl(z_act)).squeeze(-1)
        adv_dom = self.adv_domain_from_aff(self.grl(z_aff)).squeeze(-1)

        preds.update(
            {
                "z_activity": z_act,
                "z_affect": z_aff,
                "x_phys_hat": x_phys_hat,
                "detectability": detectability,
                "logit_detectability": logit_det,
                "exertion_masking_factor": masking,
                "adv_exert_logit": adv_aff[:, 0],
                "adv_intens_pred": torch.sigmoid(adv_aff[:, 1]),
                "adv_stress_logit": adv_act_stress,
                "adv_domain_logit": adv_dom,
            }
        )
        return preds


class DisentangledTrainer:
    """Trainer orchestrating residuals, HSIC, GRL adversaries, and counterfactual swapping."""

    def __init__(
        self,
        act_dim: int,
        phys_dim: int,
        res_dim: int,
        phys_target_indices: list[int],
        cfg: dict[str, Any],
        override_params: dict[str, Any] | None = None,
        device: torch.device | None = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg
        self.seed = seed
        self.device = device or torch.device("cpu")
        self.phys_target_indices = torch.tensor(phys_target_indices, dtype=torch.long, device=self.device)

        m_cfg = dict(cfg["models"]["disentangled"])
        if override_params:
            m_cfg.update(override_params)
        self.m_cfg = m_cfg
        self.use_residuals = bool(m_cfg.get("use_residuals", True))

        torch.manual_seed(seed)
        self.model = CounterfactualDisentanglementNet(
            act_dim=act_dim,
            phys_dim=phys_dim,
            res_dim=res_dim,
            z_act_dim=int(m_cfg.get("z_activity_dim", 16)),
            z_aff_dim=int(m_cfg.get("z_affect_dim", 16)),
            hidden_dim=int(m_cfg.get("hidden_dim", 96)),
            grl_lambda=float(m_cfg.get("grl_lambda", 1.0)),
        ).to(self.device)

    def fit(
        self,
        x_act: np.ndarray,
        x_phys: np.ndarray,
        r_phys: np.ndarray,
        mu_phys: np.ndarray,
        var_phys: np.ndarray,
        y_stress: np.ndarray,
        y_exertion: np.ndarray,
        y_intensity: np.ndarray,
        domain_ids: np.ndarray,
    ) -> list[dict[str, float]]:
        epochs = int(self.m_cfg.get("epochs", 45))
        bs = int(self.m_cfg.get("batch_size", 64))
        lr = float(self.m_cfg.get("lr", 1e-3))
        wd = float(self.m_cfg.get("weight_decay", 1e-4))

        w_hsic = float(self.m_cfg.get("hsic_weight", 2.0))
        w_adv_act = float(self.m_cfg.get("adv_activity_weight", 0.5))
        w_adv_aff = float(self.m_cfg.get("adv_affect_weight", 0.5))
        w_adv_dom = float(self.m_cfg.get("adv_domain_weight", 0.25))
        w_recon = float(self.m_cfg.get("recon_weight", 1.0))
        w_cf = float(self.m_cfg.get("cf_consistency_weight", 1.0))
        w_cf_j = float(self.m_cfg.get("cf_joint_weight", 0.5))
        w_int = float(self.m_cfg.get("intensity_weight", 1.0))
        w_joint = float(self.m_cfg.get("joint_weight", 0.5))

        r_input = r_phys if self.use_residuals else np.zeros_like(r_phys)

        s_valid = y_stress >= 0
        pos_s = max(float(np.sum(y_stress[s_valid] == 1)), 1.0)
        neg_s = max(float(np.sum(y_stress[s_valid] == 0)), 1.0)
        pos_w_s = torch.tensor([neg_s / pos_s], device=self.device, dtype=torch.float32)

        e_valid = y_exertion >= 0
        pos_e = max(float(np.sum(y_exertion[e_valid] == 1)), 1.0)
        neg_e = max(float(np.sum(y_exertion[e_valid] == 0)), 1.0)
        pos_w_e = torch.tensor([neg_e / pos_e], device=self.device, dtype=torch.float32)

        # Anchor base physiological uncertainty strictly from training-fold non-exertion windows
        rest_tr = y_exertion != 1
        if not np.any(rest_tr):
            rest_tr = np.ones(len(var_phys), dtype=bool)
        base_sig = float(np.median(np.sqrt(np.mean(var_phys[rest_tr], axis=1) + 1e-4)))
        self.model.base_sigma_phys.fill_(base_sig)

        xa_all = torch.from_numpy(x_act).float().to(self.device)
        xp_all = torch.from_numpy(x_phys).float().to(self.device)
        rp_all = torch.from_numpy(r_input).float().to(self.device)
        mu_all = torch.from_numpy(mu_phys).float().to(self.device)
        var_all = torch.from_numpy(var_phys).float().to(self.device)
        sb_all = torch.from_numpy(y_stress).long().to(self.device)
        eb_all = torch.from_numpy(y_exertion).long().to(self.device)
        ib_all = torch.from_numpy(np.nan_to_num(y_intensity, nan=-1.0)).float().to(self.device)
        db_all = torch.from_numpy(domain_ids).long().to(self.device)
        n_rows = xa_all.size(0)

        g = torch.Generator()
        g.manual_seed(self.seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        history: list[dict[str, float]] = []
        self.model.train()

        for _ in range(epochs):
            sums = {"total": 0.0, "task": 0.0, "hsic": 0.0, "cf": 0.0, "recon": 0.0}
            nb = 0
            perm_batch = torch.randperm(n_rows, generator=g).to(self.device)
            for start in range(0, n_rows, bs):
                b_idx = perm_batch[start : start + bs]
                xa = xa_all[b_idx]
                xp = xp_all[b_idx]
                rp = rp_all[b_idx]
                mu_b = mu_all[b_idx]
                var_b = var_all[b_idx]
                sb = sb_all[b_idx]
                eb = eb_all[b_idx]
                ib = ib_all[b_idx]
                db = db_all[b_idx]

                out = self.model(xa, xp, rp, var_phys=var_b)
                ms = sb >= 0
                me = eb >= 0
                mi = ib >= 0.0

                loss_s = masked_bce_with_logits(out["logit_stress"], sb, ms, pos_weight=pos_w_s)
                loss_e = masked_bce_with_logits(out["logit_exertion"], eb, me, pos_weight=pos_w_e)
                loss_i = F.smooth_l1_loss(out["intensity"][mi], ib[mi]) if torch.any(mi) else torch.tensor(0.0, device=self.device)

                # Train identifiability confidence head on detached stress correctness (no task interference)
                if torch.any(ms):
                    correct_s = ((out["p_stress"].detach() >= 0.5).long() == sb).float()
                    loss_det = F.binary_cross_entropy_with_logits(
                        out["logit_detectability"][ms], correct_s[ms]
                    )
                else:
                    loss_det = torch.tensor(0.0, device=self.device)

                # Observed non-mixed joint calibration (when both S and E known on real sample, e.g. WESAD S=0/1, E=0 -> joint=0)
                m_real_joint = ms & me
                if torch.any(m_real_joint):
                    y_j = (sb[m_real_joint] * eb[m_real_joint]).float()
                    p_j = torch.clamp(out["p_joint"][m_real_joint], 1e-5, 1.0 - 1e-5)
                    loss_j = F.binary_cross_entropy(p_j, y_j)
                else:
                    loss_j = torch.tensor(0.0, device=self.device)

                loss_task = loss_s + loss_e + w_int * loss_i + w_joint * loss_j
                loss_recon = F.mse_loss(out["x_phys_hat"], xp)
                loss_hsic = normalized_hsic_rbf(out["z_activity"], out["z_affect"]) if w_hsic > 0 else torch.tensor(0.0, device=self.device)

                # Adversarial losses (gradients flipped by GRL)
                loss_adv = torch.tensor(0.0, device=self.device)
                if w_adv_act > 0 and torch.any(me):
                    loss_adv = loss_adv + w_adv_act * masked_bce_with_logits(out["adv_exert_logit"], eb, me)
                    if torch.any(mi):
                        loss_adv = loss_adv + 0.5 * w_adv_act * F.mse_loss(out["adv_intens_pred"][mi], ib[mi])
                if w_adv_aff > 0 and torch.any(ms):
                    loss_adv = loss_adv + w_adv_aff * masked_bce_with_logits(out["adv_stress_logit"], sb, ms)
                if w_adv_dom > 0 and len(torch.unique(db)) > 1:
                    # Enforce dataset-identity invariance on non-stress windows in z_affect
                    m_dom = sb != 1
                    if torch.any(m_dom) and len(torch.unique(db[m_dom])) > 1:
                        loss_adv = loss_adv + w_adv_dom * F.binary_cross_entropy_with_logits(
                            out["adv_domain_logit"][m_dom], db[m_dom].float()
                        )

                # Counterfactual swapping (ONLY within training batches, bounded to <=256 pairs/step)
                if (w_cf > 0 or w_cf_j > 0) and xa.size(0) >= 4:
                    cf_n = min(256, xa.size(0))
                    perm = build_counterfactual_permutation(sb[:cf_n], eb[:cf_n], generator=g)
                    cf_losses = compute_counterfactual_losses(
                        model=self.model,
                        z_act=out["z_activity"][:cf_n],
                        z_aff=out["z_affect"][:cf_n],
                        x_act=xa[:cf_n],
                        mu_phys=mu_b[:cf_n],
                        var_phys=var_b[:cf_n],
                        y_stress=sb[:cf_n],
                        y_exertion=eb[:cf_n],
                        y_intensity=ib[:cf_n],
                        phys_target_indices=self.phys_target_indices,
                        use_residuals=self.use_residuals,
                        perm=perm,
                    )
                    loss_cf = w_cf * cf_losses["cf_consistency"] + w_cf_j * cf_losses["cf_joint"]
                else:
                    loss_cf = torch.tensor(0.0, device=self.device)

                total = loss_task + 0.5 * loss_det + w_recon * loss_recon + w_hsic * loss_hsic + loss_adv + loss_cf

                opt.zero_grad()
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()

                sums["total"] += float(total.item())
                sums["task"] += float(loss_task.item())
                sums["hsic"] += float(loss_hsic.item())
                sums["cf"] += float(loss_cf.item())
                sums["recon"] += float(loss_recon.item())
                nb += 1

            sched.step()
            history.append({k: v / max(nb, 1) for k, v in sums.items()})
        return history

    @torch.no_grad()
    def predict(
        self,
        x_act: np.ndarray,
        x_phys: np.ndarray,
        r_phys: np.ndarray,
        var_phys: np.ndarray | None = None,
        batch_size: int = 256,
    ) -> dict[str, np.ndarray]:
        self.model.eval()
        r_input = r_phys if self.use_residuals else np.zeros_like(r_phys)
        out_dict: dict[str, list[np.ndarray]] = {
            "p_stress": [],
            "p_exertion": [],
            "p_joint": [],
            "exertion_intensity": [],
            "detectability": [],
            "exertion_masking_factor": [],
            "z_activity": [],
            "z_affect": [],
            "x_phys_hat": [],
        }
        for i in range(0, len(x_act), batch_size):
            xa = torch.from_numpy(x_act[i : i + batch_size]).float().to(self.device)
            xp = torch.from_numpy(x_phys[i : i + batch_size]).float().to(self.device)
            rp = torch.from_numpy(r_input[i : i + batch_size]).float().to(self.device)
            vp = (
                torch.from_numpy(var_phys[i : i + batch_size]).float().to(self.device)
                if var_phys is not None
                else None
            )
            res = self.model(xa, xp, rp, var_phys=vp)
            out_dict["p_stress"].append(res["p_stress"].cpu().numpy())
            out_dict["p_exertion"].append(res["p_exertion"].cpu().numpy())
            out_dict["p_joint"].append(res["p_joint"].cpu().numpy())
            out_dict["exertion_intensity"].append(res["intensity"].cpu().numpy())
            out_dict["detectability"].append(res["detectability"].cpu().numpy())
            out_dict["exertion_masking_factor"].append(res["exertion_masking_factor"].cpu().numpy())
            out_dict["z_activity"].append(res["z_activity"].cpu().numpy())
            out_dict["z_affect"].append(res["z_affect"].cpu().numpy())
            out_dict["x_phys_hat"].append(res["x_phys_hat"].cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in out_dict.items()}
