"""
Neural backbones and Record-Local Multi-Resolution Tabular Spectral Bank (MR-TSB)
for FedSPADE and all nine 2025-2026 frontier baselines.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# MR-TSB constants: multi-scale RFF bandwidths and channel weights (direct, periodic, RFF)
RFF_SCALES = (1.0, 2.0, 3.5)
CHANNEL_WEIGHTS = (1.05, 1.75, 0.95)

class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.10):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x))
        h = self.drop(self.fc1(h))
        h = F.silu(self.norm2(h))
        h = self.fc2(h)
        return x + h


class ResTabularNet(nn.Module):
    """Compact Residual LayerNorm Tabular Detector shared across all 9 baselines."""
    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 128, latent_dim: int = 96):
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.in_scale = nn.Parameter(torch.ones(in_dim))
        self.in_shift = nn.Parameter(torch.zeros(in_dim))
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = ResBlock(hidden_dim, dropout=0.10)
        self.block2 = ResBlock(hidden_dim, dropout=0.10)
        self.feat_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.classifier = nn.Linear(latent_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = x * self.in_scale + self.in_shift
        h = self.in_proj(h)
        h = self.block1(h)
        h = self.block2(h)
        return self.feat_proj(h)

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        z = self.encode(x)
        logits = self.classifier(z)
        if return_feat:
            return logits, z
        return logits


class MultiResSpectralBank(nn.Module):
    """
    Strictly record-local, data-independent Block-Diagonal Multi-Resolution Tabular
    Spectral Bank (MR-TSB):
      phi_spade: R^{d_x} -> S^{d_r - 1}  (||phi_spade(x)||_2 = 1 strictly).

    Partitioned into M = 5 unit-normalized spectral blocks with fixed per-block norms
    tw_m (sum_m tw_m^2 = 1), giving exact block-diagonal Gram Frobenius sensitivity
    c_blk = sqrt(sum_m tw_m^4) < 1 (Theorem 1):
      - Block 0 (Direct dual-scale tanh channel) : d_dir = min(in_dim, 64)
      - Blocks 1-2 (Periodic Fourier sub-blocks) : d_per = int(0.56 * (out_dim - d_dir))
      - Blocks 3-4 (Multi-Scale Global RFF)      : d_rf  = out_dim - d_dir - d_per

    Controlled ablations (strictly equal dimension d_r and identical block structure
    so DP noise variance and c_blk are matched):
      - `use_periodic=False`: replaces periodic Fourier basis with an orthogonal linear
        random projection (retaining Direct + Multi-Scale Global RFF only)
      - `use_multiscale_rff=False`: replaces nonlinear multi-scale RFF with an orthogonal
        linear random projection (retaining Direct + Periodic Fourier only)
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int = 288,
        seed: int = 12345,
        use_periodic: bool = True,
        use_multiscale_rff: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_periodic = use_periodic
        self.use_multiscale_rff = use_multiscale_rff
        g = torch.Generator().manual_seed(seed)

        self.d_dir = min(in_dim, 64)
        rem = max(32, out_dim - self.d_dir)
        d_per = int(rem * 0.56)
        d_rf = rem - d_per
        self.d_per = d_per
        self.d_rf = d_rf

        w_dir, w_per, w_rf = CHANNEL_WEIGHTS
        w_norm = math.sqrt(w_dir * w_dir + w_per * w_per + w_rf * w_rf)
        tw_dir, tw_per, tw_rf = w_dir / w_norm, w_per / w_norm, w_rf / w_norm
        p1 = d_per // 2
        r1 = d_rf // 2
        self.blocks = [
            (0, self.d_dir, tw_dir),
            (self.d_dir, self.d_dir + p1, tw_per / math.sqrt(2.0)),
            (self.d_dir + p1, self.d_dir + d_per, tw_per / math.sqrt(2.0)),
            (self.d_dir + d_per, self.d_dir + d_per + r1, tw_rf / math.sqrt(2.0)),
            (self.d_dir + d_per + r1, out_dim, tw_rf / math.sqrt(2.0)),
        ]
        # Exact Frobenius sensitivity of block-diagonal Gram G_blk = blkdiag(G_1..G_5)
        self.c_blk = math.sqrt(sum(tw ** 4 for _, _, tw in self.blocks))
        # Tri-modal equal-modality weights (1/3 Direct, 1/3 Periodic, 1/3 Multi-Scale RFF)
        self.ood_block_weights = (1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0)

        if in_dim > self.d_dir:
            Qd, _ = torch.linalg.qr(torch.randn((in_dim, self.d_dir), generator=g))
            self.register_buffer("P_dir", Qd)
        else:
            self.register_buffer("P_dir", torch.eye(in_dim))

        if use_periodic:
            n_freq = max(3, min(6, (d_per // 2) // max(in_dim, 1) + 2))
            raw_per = 2 * in_dim * n_freq
            scales_p = torch.logspace(-0.35, 0.90, n_freq)
            self.register_buffer("freqs", torch.randn((in_dim, n_freq), generator=g) * scales_p.unsqueeze(0))
            self.register_buffer("phases", torch.rand((in_dim, n_freq), generator=g) * 2.0 * math.pi)
            if raw_per != d_per:
                Q0, _ = torch.linalg.qr(torch.randn((max(raw_per, d_per), min(raw_per, d_per)), generator=g))
                P0 = Q0[:raw_per, :d_per] if raw_per >= d_per else Q0[:d_per, :raw_per].T
                self.register_buffer("P0", P0 * math.sqrt(float(raw_per) / float(d_per)))
            else:
                self.register_buffer("P0", torch.eye(d_per))
            self.P_per_lin = None
        else:
            # Equal-dimension ablation: orthogonal linear random projection (replaces periodic Fourier basis)
            self.freqs = None
            g_plin = torch.Generator().manual_seed(99992)
            Qp, _ = torch.linalg.qr(torch.randn((max(in_dim, d_per), min(in_dim, d_per)), generator=g_plin))
            Pplin = Qp[:in_dim, :d_per] if in_dim >= d_per else Qp[:d_per, :in_dim].T
            self.register_buffer("P_per_lin", Pplin)

        if use_multiscale_rff:
            Ws, bs = [], []
            for sc, ch in zip(RFF_SCALES, [d_rf // 3, d_rf // 3, d_rf - 2 * (d_rf // 3)]):
                Ws.append(torch.randn((in_dim, ch), generator=g) * (sc / math.sqrt(in_dim)))
                bs.append(torch.rand((ch,), generator=g) * 2.0 * math.pi)
            self.register_buffer("W_rf", torch.cat(Ws, dim=1))
            self.register_buffer("b_rf", torch.cat(bs, dim=0))
            self.P_rf_lin = None
        else:
            # Equal-dimension ablation: orthogonal linear random projection (replaces nonlinear multi-scale RFF)
            g_lin = torch.Generator().manual_seed(99991)
            Ql, _ = torch.linalg.qr(torch.randn((max(in_dim, d_rf), min(in_dim, d_rf)), generator=g_lin))
            Plin = Ql[:in_dim, :d_rf] if in_dim >= d_rf else Ql[:d_rf, :in_dim].T
            self.register_buffer("P_rf_lin", Plin)
            self.W_rf = None
            self.b_rf = None

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sq = torch.tanh(x / 0.40) + 0.45 * torch.tanh(x / 3.0)
        f_dir = x_sq @ self.P_dir

        if self.use_periodic:
            ang = x.unsqueeze(-1) * self.freqs.unsqueeze(0) + self.phases.unsqueeze(0)
            s_part = torch.sin(ang) - 0.5 * torch.sin(self.phases).unsqueeze(0)
            c_part = torch.cos(ang) - 0.5 * torch.cos(self.phases).unsqueeze(0)
            f_per = torch.cat([s_part, c_part], dim=-1).reshape(x.shape[0], -1) @ self.P0
        else:
            f_per = x_sq @ self.P_per_lin

        if self.use_multiscale_rff:
            f_rf = torch.cos(x @ self.W_rf + self.b_rf)
        else:
            f_rf = x_sq @ self.P_rf_lin

        raw = torch.cat([f_dir, f_per, f_rf], dim=1)
        parts = []
        for a, e, tw in self.blocks:
            sub = raw[:, a:e]
            parts.append((sub / torch.linalg.norm(sub, dim=1, keepdim=True).clamp(min=1e-6)) * tw)
        return torch.cat(parts, dim=1)


def make_fixed_etf_matrix(num_classes: int, latent_dim: int, device: torch.device) -> torch.Tensor:
    """Exact Equiangular Tight Frame (ETF) dictionary for faithful Fed-GCC (KBS 2025)."""
    C = num_classes
    I_c = torch.eye(C, dtype=torch.float32)
    centered = I_c - (1.0 / C) * torch.ones((C, C), dtype=torch.float32)
    gen = torch.Generator().manual_seed(777)
    U, _ = torch.linalg.qr(torch.randn((latent_dim, C), generator=gen))
    etf = centered @ U.T
    return F.normalize(etf, dim=1).to(device)
