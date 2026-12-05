"""Deep learning sequence baselines: 1D-CNN, CNN-LSTM, and Transformer."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class TemporalAttentionPool(nn.Module):
    """Additive attention pooling producing interpretable temporal importance weights."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, D)
        attn_logits = self.proj(x).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        pooled = torch.sum(x * attn_weights.unsqueeze(-1), dim=1)
        return pooled, attn_weights


class MultiTaskHead(nn.Module):
    """Shared multi-task head enforcing Frechet-Hoeffding bounds on joint probability."""

    def __init__(self, in_dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.stress_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 48), nn.GELU(), nn.Linear(48, 1)
        )
        self.exertion_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 48), nn.GELU(), nn.Linear(48, 1)
        )
        self.intensity_head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 48), nn.GELU(), nn.Linear(48, 1), nn.Sigmoid()
        )
        self.joint_gate = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(in_dim, 32), nn.GELU(), nn.Linear(32, 1)
        )

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        logit_s = self.stress_head(feat).squeeze(-1)
        logit_e = self.exertion_head(feat).squeeze(-1)
        p_s = torch.sigmoid(logit_s)
        p_e = torch.sigmoid(logit_e)
        intens = self.intensity_head(feat).squeeze(-1)

        # Frechet-Hoeffding coherent probability bounds [max(0, ps+pe-1), min(ps, pe)]
        lower = torch.clamp(p_s + p_e - 1.0, min=0.0)
        upper = torch.minimum(p_s, p_e)
        alpha = torch.sigmoid(self.joint_gate(feat).squeeze(-1))
        p_joint = lower + (upper - lower) * alpha
        return {
            "logit_stress": logit_s,
            "logit_exertion": logit_e,
            "p_stress": p_s,
            "p_exertion": p_e,
            "p_joint": p_joint,
            "intensity": intens,
        }


class _ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 5, stride: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        pad = k // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=k, stride=stride, padding=pad)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=k, stride=1, padding=pad)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class Res1DCNNModel(nn.Module):
    """Multi-scale 1D Residual CNN baseline operating on 32 Hz physiological sequences."""

    def __init__(self, in_channels: int = 7, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            _ResBlock1D(in_channels, 24, k=11, stride=8, dropout=dropout),
            _ResBlock1D(24, 36, k=5, stride=4, dropout=dropout),
            _ResBlock1D(36, 48, k=3, stride=2, dropout=dropout),
        )
        self.pool = TemporalAttentionPool(48)
        self.head = MultiTaskHead(48, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.size(-1) > 1000:
            x = F.avg_pool1d(x, kernel_size=2, stride=2)
        h = self.stem(x).transpose(1, 2)  # (B, T', 48)
        pooled, attn = self.pool(h)
        out = self.head(pooled)
        out["attn_weights"] = attn
        return out


class CNNLSTMModel(nn.Module):
    """CNN-LSTM temporal sequence baseline with bidirectional LSTM and attention pooling."""

    def __init__(self, in_channels: int = 7, dropout: float = 0.25) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            _ResBlock1D(in_channels, 24, k=11, stride=8, dropout=dropout),
            _ResBlock1D(24, 32, k=5, stride=4, dropout=dropout),
        )  # 960 -> 30 frames (2.0 s resolution)
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=32,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pool = TemporalAttentionPool(64)
        self.head = MultiTaskHead(64, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.size(-1) > 1000:
            x = F.avg_pool1d(x, kernel_size=2, stride=2)
        h = self.cnn(x).transpose(1, 2)
        h, _ = self.lstm(h)
        pooled, attn = self.pool(h)
        out = self.head(pooled)
        out["attn_weights"] = attn
        return out


class PhysioTransformerModel(nn.Module):
    """Patch-stem Temporal Transformer baseline with interpretable attention pooling."""

    def __init__(self, in_channels: int = 7, dropout: float = 0.25, seq_len: int = 1920) -> None:
        super().__init__()
        # Strided patch embedding on 16 Hz -> 30 tokens (2-second patches)
        self.patch = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=8, padding=4),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 48, kernel_size=7, stride=4, padding=2),
            nn.BatchNorm1d(48),
            nn.GELU(),
        )
        max_tokens = max(128, seq_len // 16)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_tokens, 48))
        nn.init.normal_(self.pos_emb, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=48,
            nhead=4,
            dim_feedforward=96,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1, enable_nested_tensor=False)
        self.pool = TemporalAttentionPool(48)
        self.head = MultiTaskHead(48, dropout=dropout)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.size(-1) > 1000:
            x = F.avg_pool1d(x, kernel_size=2, stride=2)
        h = self.patch(x).transpose(1, 2)  # (B, T', 48)
        h = h + self.pos_emb[:, : h.size(1), :]
        h = self.encoder(h)
        pooled, attn = self.pool(h)
        out = self.head(pooled)
        out["attn_weights"] = attn
        return out


class DeepBaselineTrainer:
    """Trainer for 1D-CNN, CNN-LSTM, and Transformer sequence models."""

    def __init__(
        self,
        arch: str,
        cfg: dict[str, Any],
        in_channels: int = 7,
        seq_len: int = 1920,
        device: torch.device | None = None,
        seed: int = 42,
    ) -> None:
        self.arch = arch
        self.cfg = cfg
        self.seed = seed
        self.device = device or torch.device("cpu")
        d_cfg = cfg["models"]["deep_baselines"]
        dropout = float(d_cfg.get("dropout", 0.25))

        torch.manual_seed(seed)
        if arch == "1d_cnn":
            self.model: nn.Module = Res1DCNNModel(in_channels, dropout=dropout)
        elif arch == "cnn_lstm":
            self.model = CNNLSTMModel(in_channels, dropout=dropout)
        elif arch == "transformer":
            self.model = PhysioTransformerModel(in_channels, dropout=dropout, seq_len=seq_len)
        else:
            raise ValueError(f"Unknown deep baseline architecture: {arch}")
        self.model.to(self.device)

    def fit(
        self,
        X_seq: np.ndarray,
        y_stress: np.ndarray,
        y_exertion: np.ndarray,
        y_intensity: np.ndarray,
    ) -> list[float]:
        d_cfg = self.cfg["models"]["deep_baselines"]
        epochs = int(d_cfg.get("epochs", 12))
        bs = int(d_cfg.get("batch_size", 256))
        lr = float(d_cfg.get("lr", 2.5e-3))
        wd = float(d_cfg.get("weight_decay", 1e-4))

        s_valid = y_stress >= 0
        pos_s = max(float(np.sum(y_stress[s_valid] == 1)), 1.0)
        neg_s = max(float(np.sum(y_stress[s_valid] == 0)), 1.0)
        pos_w_s = torch.tensor([neg_s / pos_s], device=self.device, dtype=torch.float32)

        e_valid = y_exertion >= 0
        pos_e = max(float(np.sum(y_exertion[e_valid] == 1)), 1.0)
        neg_e = max(float(np.sum(y_exertion[e_valid] == 0)), 1.0)
        pos_w_e = torch.tensor([neg_e / pos_e], device=self.device, dtype=torch.float32)

        X_t = torch.from_numpy(X_seq).float()
        if X_t.size(-1) > 1000:
            X_t = F.avg_pool1d(X_t, kernel_size=2, stride=2)
        S_t = torch.from_numpy(y_stress).long().to(self.device)
        E_t = torch.from_numpy(y_exertion).long().to(self.device)
        I_t = torch.from_numpy(np.nan_to_num(y_intensity, nan=-1.0)).float().to(self.device)
        n = X_t.size(0)

        g = torch.Generator()
        g.manual_seed(self.seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        losses: list[float] = []
        self.model.train()

        for _ in range(epochs):
            perm = torch.randperm(n, generator=g)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                xb = X_t[idx].to(self.device)
                idx_d = idx.to(self.device)
                sb, eb, ib = S_t[idx_d], E_t[idx_d], I_t[idx_d]

                out = self.model(xb)
                loss = torch.tensor(0.0, device=self.device)
                ms = sb >= 0
                if torch.any(ms):
                    loss = loss + F.binary_cross_entropy_with_logits(
                        out["logit_stress"][ms], sb[ms].float(), pos_weight=pos_w_s
                    )
                me = eb >= 0
                if torch.any(me):
                    loss = loss + F.binary_cross_entropy_with_logits(
                        out["logit_exertion"][me], eb[me].float(), pos_weight=pos_w_e
                    )
                mi = ib >= 0.0
                if torch.any(mi):
                    loss = loss + F.smooth_l1_loss(out["intensity"][mi], ib[mi])

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item())
                n_batches += 1
            sched.step()
            losses.append(ep_loss / max(n_batches, 1))
        return losses

    @torch.no_grad()
    def predict(self, X_seq: np.ndarray, batch_size: int = 128) -> dict[str, np.ndarray]:
        self.model.eval()
        p_s, p_e, p_j, intens, attn = [], [], [], [], []
        for i in range(0, len(X_seq), batch_size):
            xb = torch.from_numpy(X_seq[i : i + batch_size]).float().to(self.device)
            out = self.model(xb)
            p_s.append(out["p_stress"].cpu().numpy())
            p_e.append(out["p_exertion"].cpu().numpy())
            p_j.append(out["p_joint"].cpu().numpy())
            intens.append(out["intensity"].cpu().numpy())
            attn.append(out["attn_weights"].cpu().numpy())
        return {
            "p_stress": np.concatenate(p_s),
            "p_exertion": np.concatenate(p_e),
            "p_joint": np.concatenate(p_j),
            "exertion_intensity": np.concatenate(intens),
            "attn_weights": np.concatenate(attn),
        }
