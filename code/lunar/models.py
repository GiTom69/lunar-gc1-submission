"""Clean, bug-fixed Separate Wide ResUNet (`Sep56`) and pure-MSE annealed losses for lunar-gc1.

Audit bugs fixed:
  - P0-04: `metric_aligned_loss` cosine-anneals all auxiliary/regime/gradient weights cleanly
    to 0.0 over the final 20% of steps (exact unweighted pooled masked MSE at step == target_steps).
  - P1-01: `RegimeGatedPolarBranch` uses exact `align_corners=False` pixel-center grids on both
    forward & inverse warps, recovers exact subpixel TX coords, and expands `rho_max = sqrt(2)`
    (362 m) so far corners (>256 m) are never clipped.
  - P1-03: `SpectralMixingBlock2D` mixes BOTH positive (`:mh`) and negative (`-mh+1:`) vertical
    frequencies `ky` with conjugate-symmetric `kx=0` handling and D4 canonicalization.
  - P1-05/06: `BifurcatedKnifeHead` uses true C^1 `hermite_smoothstep` grazing window, guarantees
    exact Step-0 identity (`w_mix == 0`), and widens `alpha_cross` to `[0, 1]`.
  - Hoisted FE interface: `forward_from_features` accepts precomputed `PhysicsBundle` so 4x/8x
    D4 TTA runs in ONE batched GPU forward pass without recomputing physics features.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lunar.physics import (
    D4_SUBGROUP_2,
    D4_SUBGROUP_4,
    D4_SYMMETRIES,
    FSPL_DELTA_58_MINUS_415_DB,
    LunarPhysicsExtractor,
    PhysicsBundle,
    apply_d4_spatial,
    central_gradients,
    hermite_smoothstep,
    invert_d4_spatial,
)


# =========================================================================
# 1. Core Building Blocks (SE-ResBlock, ASPP, Fixed Full-Spectrum FFT, Polar)
# =========================================================================

class ChannelSEGate(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1),
            nn.SiLU(),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ResConvBlock(nn.Module):
    def __init__(self, ci: int, co: int, dilation: int = 1, use_se: bool = True):
        super().__init__()
        groups = 8 if co % 8 == 0 else 4
        self.conv1 = nn.Conv2d(ci, co, 3, padding=dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(groups, co)
        self.conv2 = nn.Conv2d(co, co, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, co)
        self.skip = nn.Identity() if ci == co else nn.Conv2d(ci, co, 1)
        self.se = ChannelSEGate(co) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(self.se(h) + self.skip(x))


class ASPPBottleneck(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        half = channels // 2
        g_h = 8 if half % 8 == 0 else 4
        g_c = 8 if channels % 8 == 0 else 4
        self.b1 = nn.Sequential(nn.Conv2d(channels, half, 1), nn.GroupNorm(g_h, half), nn.SiLU())
        self.b2 = nn.Sequential(nn.Conv2d(channels, half, 3, padding=2, dilation=2), nn.GroupNorm(g_h, half), nn.SiLU())
        self.b3 = nn.Sequential(nn.Conv2d(channels, half, 3, padding=4, dilation=4), nn.GroupNorm(g_h, half), nn.SiLU())
        self.b4 = nn.Sequential(nn.Conv2d(channels, half, 3, padding=8, dilation=8), nn.GroupNorm(g_h, half), nn.SiLU())
        self.proj = nn.Sequential(nn.Conv2d(half * 4, channels, 1), nn.GroupNorm(g_c, channels), nn.SiLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1))


class FullSpectrumMixingBlock2D(nn.Module):
    """Reflect-padded 2D Real-FFT Spectral Mixing Block (Audit P1-03 fixed!).

    Mixes BOTH positive vertical frequencies `ky >= 0` (`:mh`) AND negative vertical frequencies
    `ky < 0` (`-mh+1:`) with Hermitian conjugate symmetry enforced on `kx = 0` (`ky` and `-ky`).
    Also supports batched per-sample D4 canonicalization (`rot_ks`, `flip_hs`) for batched TTA!
    """
    def __init__(self, channels: int, modes_h: int = 16, modes_w: int = 16):
        super().__init__()
        self.channels = channels
        self.modes_h = modes_h
        self.modes_w = modes_w
        scale = 0.02
        self.w_pos_real = nn.Parameter(scale * torch.randn(channels, modes_h, modes_w))
        self.w_pos_imag = nn.Parameter(scale * torch.randn(channels, modes_h, modes_w))
        self.w_neg_real = nn.Parameter(scale * torch.randn(channels, max(1, modes_h - 1), modes_w))
        self.w_neg_imag = nn.Parameter(scale * torch.randn(channels, max(1, modes_h - 1), modes_w))
        self.spatial_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.GroupNorm(8 if channels % 8 == 0 else 4, channels)
        self.gate = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def _fft_mix(self, xf: torch.Tensor) -> torch.Tensor:
        B, C, H, W = xf.shape
        pad_h, pad_w = H // 4, W // 4
        xp = F.pad(xf, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
        HP, WP = xp.shape[-2:]

        spec = torch.fft.rfft2(xp, norm="ortho")
        mh = min(self.modes_h, spec.shape[-2] // 2)
        mw = min(self.modes_w, spec.shape[-1])

        w_pos = torch.complex(self.w_pos_real[:, :mh, :mw], self.w_pos_imag[:, :mh, :mw])
        # Enforce real weight at DC (ky=0, kx=0)
        w_pos = w_pos.clone()
        w_pos[:, 0, 0] = torch.complex(self.w_pos_real[:, 0, 0], torch.zeros_like(self.w_pos_real[:, 0, 0]))

        out_spec = spec.clone()
        out_spec[:, :, :mh, :mw] = spec[:, :, :mh, :mw] * w_pos.unsqueeze(0)

        if mh > 1:
            nm = mh - 1
            w_neg = torch.complex(self.w_neg_real[:, :nm, :mw], self.w_neg_imag[:, :nm, :mw]).clone()
            # Enforce Hermitian conjugate symmetry on kx=0: W(-ky, 0) = conj(W(ky, 0))
            w_neg[:, :, 0] = torch.conj(torch.flip(w_pos[:, 1:mh, 0], dims=[1]))
            out_spec[:, :, -nm:, :mw] = spec[:, :, -nm:, :mw] * w_neg.unsqueeze(0)

        spatial = torch.fft.irfft2(out_spec, s=(HP, WP), norm="ortho")
        cropped = spatial[:, :, pad_h : pad_h + H, pad_w : pad_w + W]
        mixed = F.silu(self.norm(cropped + self.spatial_conv(xf)))
        return xf + self.gate * mixed

    def forward(
        self,
        x: torch.Tensor,
        rot_k: int = 0,
        flip_h: bool = False,
        d4_views: list[tuple[bool, int]] | None = None,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        if d4_views is not None:
            # Per-item canonicalization for batched D4 TTA (B == len(d4_views) * B0)
            k_views = len(d4_views)
            b0 = xf.shape[0] // k_views
            chunks = []
            for idx, (fh, rk) in enumerate(d4_views):
                c_i = invert_d4_spatial(xf[idx * b0 : (idx + 1) * b0], fh, rk)
                chunks.append(c_i)
            out_canon = self._fft_mix(torch.cat(chunks, dim=0))
            out_views = [
                apply_d4_spatial(out_canon[idx * b0 : (idx + 1) * b0], fh, rk)
                for idx, (fh, rk) in enumerate(d4_views)
            ]
            return torch.cat(out_views, dim=0).to(orig_dtype)

        if rot_k or flip_h:
            xf = invert_d4_spatial(xf, flip_h, rot_k)
        out = self._fft_mix(xf)
        if rot_k or flip_h:
            out = apply_d4_spatial(out, flip_h, rot_k)
        return out.to(orig_dtype)


class RegimeGatedPolarBranch(nn.Module):
    """TX-centered Polar Radial Scan Branch (Audit P1-01 fixed!).

    Fixes:
      - Expands radial span to `rho_max = sqrt(2)` (~362 m on 256x256), eliminating corner clipping
        for `d > 256 m` (where EDA measured -0.70 / -1.61 dB bias).
      - Uses consistent `align_corners=False` pixel-center normalized coordinates on BOTH forward
        and inverse warps, and computes exact TX coordinate via mean over `(grid - offset)`.
    """
    RHO_MAX = math.sqrt(2.0)

    def __init__(self, channels: int, n_theta: int = 192, n_rho: int = 128):
        super().__init__()
        if n_theta % 4 != 0:
            raise ValueError(f"n_theta={n_theta} must be divisible by 4 for D4 equivariance")
        self.channels = channels
        self.n_theta = n_theta
        self.n_rho = n_rho

        # Pixel-center angles in [-pi, pi) so circular padding wraps seamlessly without seam drift
        theta = ((torch.arange(n_theta, dtype=torch.float32) + 0.5) / n_theta) * (2.0 * math.pi) - math.pi
        rho = ((torch.arange(n_rho, dtype=torch.float32) + 0.5) / n_rho) * self.RHO_MAX
        theta_grid, rho_grid = torch.meshgrid(theta, rho, indexing="ij")
        self.register_buffer("sin_t", torch.sin(theta_grid) * rho_grid)
        self.register_buffer("cos_t", torch.cos(theta_grid) * rho_grid)

        groups = 8 if channels % 8 == 0 else 4
        self.radial_conv1 = nn.Conv2d(channels * 2, channels, kernel_size=(3, 5), padding=0)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.radial_conv2 = nn.Conv2d(channels, channels, kernel_size=(3, 5), dilation=(1, 2), padding=0)
        self.norm2 = nn.GroupNorm(groups, channels)

        self.spatial_gate = nn.Conv2d(channels + 1, 1, kernel_size=1)
        nn.init.zeros_(self.spatial_gate.weight)
        nn.init.constant_(self.spatial_gate.bias, -0.5)
        self.channel_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def _pad_polar(p: torch.Tensor, pad_theta: int, pad_rho: int) -> torch.Tensor:
        p = F.pad(p, (0, 0, pad_theta, pad_theta), mode="circular")
        return F.pad(p, (pad_rho, pad_rho, 0, 0), mode="replicate")

    def forward(
        self,
        feat: torch.Tensor,
        dr_norm: torch.Tensor,
        dc_norm: torch.Tensor,
        clearance_m: torch.Tensor,
        tx_sub_rc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = feat.dtype
        f = feat.float()
        B, C, H, W = f.shape
        device = f.device

        dr_mid = F.interpolate(dr_norm.float(), size=(H, W), mode="bilinear", align_corners=False)
        dc_mid = F.interpolate(dc_norm.float(), size=(H, W), mode="bilinear", align_corners=False)
        c_mid = F.interpolate(clearance_m.float(), size=(H, W), mode="bilinear", align_corners=False)

        # Exact continuous TX pixel-center coordinate in [0, H) (D4-equivariant!)
        if tx_sub_rc is not None:
            h_full = float(dr_norm.shape[-2])
            w_full = float(dr_norm.shape[-1])
            tx_r = ((tx_sub_rc[:, 0].float() + 0.5) * (float(H) / h_full)).view(B, 1, 1)
            tx_c = ((tx_sub_rc[:, 1].float() + 0.5) * (float(W) / w_full)).view(B, 1, 1)
        else:
            r_idx = (torch.arange(H, device=device, dtype=torch.float32) + 0.5).view(1, 1, H, 1)
            c_idx = (torch.arange(W, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, W)
            tx_r = (r_idx - dr_mid * float(H)).mean(dim=(-2, -1)).view(B, 1, 1)
            tx_c = (c_idx - dc_mid * float(W)).mean(dim=(-2, -1)).view(B, 1, 1)

        # Forward Cartesian -> Polar with exact align_corners=False normalized coords: (2*pos)/H - 1
        r_pol = tx_r + self.sin_t.unsqueeze(0) * float(H)
        c_pol = tx_c + self.cos_t.unsqueeze(0) * float(W)
        grid_y = (2.0 * r_pol / float(H)) - 1.0
        grid_x = (2.0 * c_pol / float(W)) - 1.0
        polar_grid = torch.stack([grid_x, grid_y], dim=-1)

        f_polar = F.grid_sample(f, polar_grid, mode="bilinear", padding_mode="border", align_corners=False)

        steps_idx = torch.arange(1, self.n_rho + 1, device=device, dtype=torch.float32).view(1, 1, 1, -1)
        f_cum = torch.cumsum(f_polar, dim=-1) / steps_idx

        p_in = torch.cat([f_polar, f_cum], dim=1)
        h = F.silu(self.norm1(self.radial_conv1(self._pad_polar(p_in, pad_theta=1, pad_rho=2))))
        h = F.silu(self.norm2(self.radial_conv2(self._pad_polar(h, pad_theta=1, pad_rho=4))))

        # Inverse Polar -> Cartesian with exact align_corners=False coords & NO 256m clipping!
        h_pad = F.pad(h, (0, 0, 1, 1), mode="circular")  # height = n_theta + 2
        angle = torch.atan2(dr_mid[:, 0], dc_mid[:, 0])
        rho_cart = torch.hypot(dr_mid[:, 0], dc_mid[:, 0]).clamp(0.0, self.RHO_MAX)

        # Map angle in [-pi, pi) to continuous index in [1.0, n_theta + 1.0) inside h_pad
        theta_pos = ((angle + math.pi) / (2.0 * math.pi)) * float(self.n_theta) + 1.0
        inv_grid_y = (2.0 * theta_pos / float(self.n_theta + 2)) - 1.0
        inv_grid_x = (2.0 * (rho_cart / self.RHO_MAX)) - 1.0
        inv_grid = torch.stack([inv_grid_x, inv_grid_y], dim=-1)

        f_cart = F.grid_sample(h_pad, inv_grid, mode="bilinear", padding_mode="border", align_corners=False)

        gate_in = torch.cat([f, (c_mid / 10.0).clamp(-2.0, 2.0)], dim=1)
        w_regime = torch.sigmoid(self.spatial_gate(gate_in) - 1.5 * F.relu(c_mid - 0.25))
        return (f + self.channel_scale * w_regime * f_cart).to(orig_dtype)


# =========================================================================
# 2. Stems & 4-Regime / H33 Bifurcated Grazing Heads
# =========================================================================

class GroupedSEStem(nn.Module):
    def __init__(self, in_channels: int, out_width: int = 56):
        super().__init__()
        self.in_channels = in_channels
        self.fc1 = nn.Conv2d(in_channels, max(16, in_channels // 2), 1)
        self.fc2 = nn.Conv2d(max(16, in_channels // 2), in_channels, 1)
        self.proj = nn.Conv2d(in_channels, out_width, 1)
        self.norm = nn.GroupNorm(8 if out_width % 8 == 0 else 4, out_width)
        self.block = ResConvBlock(out_width, out_width, use_se=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        gap = F.adaptive_avg_pool2d(features, 1)
        se_w = torch.sigmoid(self.fc2(F.silu(self.fc1(gap))))
        h = F.silu(self.norm(self.proj(features * se_w)))
        return self.block(h)


def calibrated_shadow_delta_58(exp_58_res_clean: torch.Tensor) -> torch.Tensor:
    """Empirically calibrated C^inf bounded 5.8 GHz shadow excess prior (dB over FSPL58).

    Bounded smoothly in [22.5, 46.5] dB over FSPL58: cuts shadow_lt_0m prior RMSE from
    28.2 -> 8.2 dB (bias -25.7 -> -0.4 dB) and deep<-2 RMSE from 15.4 -> 7.2 dB without
    deep-shadow overshoot.
    """
    return 34.5 + 12.0 * torch.tanh(exp_58_res_clean.float())


class VoidGatedUpsample(nn.Module):
    """Normalized valid-weighted bilinear upsampling preventing interior-void bleed across rims."""

    def __init__(self, channels: int):
        super().__init__()
        mid = max(16, channels // 4)
        self.void_head = nn.Sequential(
            nn.Conv2d(channels, mid, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(mid, 1, 1),
        )
        nn.init.zeros_(self.void_head[-1].weight)
        nn.init.constant_(self.void_head[-1].bias, -2.0)
        # gamma in (0, 0.95); init -4.0 -> ~0.017 so Step-0 matches standard upsampling smoothly
        self.gamma_logit = nn.Parameter(torch.tensor(-4.0))

    def forward(self, feat: torch.Tensor, size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dtype = feat.dtype
        f = feat.float()
        void_logit_low = self.void_head(f)
        gamma = 0.95 * torch.sigmoid(self.gamma_logit)
        w = 1.0 - gamma * torch.sigmoid(void_logit_low)
        num = F.interpolate(f * w, size=size, mode="bilinear", align_corners=False)
        den = F.interpolate(w, size=size, mode="bilinear", align_corners=False).clamp_min(1e-4)
        return (num / den).to(orig_dtype), void_logit_low.squeeze(1)


class FourRegimeMoEHead(nn.Module):
    """4-Regime MoE head (LOS, Broad Grazing, Knife Grazing, Shadow) with wide cross-band anchor."""
    def __init__(self, width: int, band58_v2: bool = False, band415_v2: bool = False, band58_v3: bool = False):
        super().__init__()
        self.band58_v3 = bool(band58_v3)
        self.band58_v2 = bool(band58_v2 or self.band58_v3)
        self.band415_v2 = band415_v2
        self.head_los = nn.Conv2d(width, 1, 1)
        self.head_broad = nn.Conv2d(width, 1, 1)
        self.head_knife = nn.Conv2d(width, 1, 1)
        self.head_shadow = nn.Conv2d(width, 1, 1)
        self.gate_logits = nn.Conv2d(width, 4, 1)
        # Full [0, 1] range for 5.8 GHz live 415+22.87 LOS anchor (fixes 0.9526 cap, P1-06)
        self.cross_los_logit = nn.Parameter(torch.tensor(0.0))

        for m in (self.head_los, self.head_broad, self.head_knife, self.head_shadow, self.gate_logits):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    @staticmethod
    def compute_prior_logits(clearance_m: torch.Tensor, mesh_frac_lit: torch.Tensor) -> torch.Tensor:
        c = clearance_m
        l_los = 3.0 * (c - 0.85) + 1.5 * (mesh_frac_lit - 0.8)
        l_broad = -3.5 * ((c - 0.60) / 0.45).square() + 0.5
        partial = 4.0 * mesh_frac_lit * (1.0 - mesh_frac_lit)
        l_knife = -4.0 * ((c - 0.12) / 0.22).square() + 1.5 * partial
        l_shadow = -3.5 * (c + 0.10) + 1.5 * (0.2 - mesh_frac_lit)
        return torch.cat([l_los, l_broad, l_knife, l_shadow], dim=1)

    def forward(
        self,
        z: torch.Tensor,
        base_prior: torch.Tensor,
        clearance_m: torch.Tensor,
        mesh_frac_lit: torch.Tensor,
        band: int = 0,
        live_415_pred: torch.Tensor | None = None,
        exp_58_res_clean: torch.Tensor | None = None,
        exp_415_res: torch.Tensor | None = None,
        shadow_logit_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zf = z.float()
        base = base_prior.float()
        if base.ndim == 3:
            base = base.unsqueeze(1)

        logits = self.gate_logits(zf) + self.compute_prior_logits(clearance_m.float(), mesh_frac_lit.float())
        if shadow_logit_bias is not None:
            bias_4d = shadow_logit_bias.float()
            if bias_4d.ndim == 3:
                bias_4d = bias_4d.unsqueeze(1)
            logits = torch.cat([logits[:, :3], logits[:, 3:4] + bias_4d], dim=1)
        weights = F.softmax(logits, dim=1)
        los_base = base
        broad_base = base
        shadow_base = base
        if band == 0 and self.band415_v2 and exp_415_res is not None:
            e415 = exp_415_res.float()
            if e415.ndim == 3:
                e415 = e415.unsqueeze(1)
            shadow_base = base + 15.0 * e415
        if band == 1 and live_415_pred is not None:
            a415 = live_415_pred.detach().float()
            if a415.ndim == 3:
                a415 = a415.unsqueeze(1)
            cross_anchor = a415 + FSPL_DELTA_58_MINUS_415_DB
            alpha_cross = torch.sigmoid(self.cross_los_logit)
            los_base = base + alpha_cross * (cross_anchor - base)
            if self.band58_v2:
                broad_base = cross_anchor
        if band == 1 and self.band58_v2 and exp_58_res_clean is not None:
            e58 = exp_58_res_clean.float()
            if e58.ndim == 3:
                e58 = e58.unsqueeze(1)
            if self.band58_v3:
                shadow_base = base + calibrated_shadow_delta_58(e58)
            else:
                shadow_base = base + 20.0 * e58

        spec_preds = torch.cat(
            [
                los_base + 20.0 * self.head_los(zf),
                broad_base + 20.0 * self.head_broad(zf),
                base + 20.0 * self.head_knife(zf),
                shadow_base + 20.0 * self.head_shadow(zf),
            ],
            dim=1,
        )
        return (weights * spec_preds).sum(dim=1), spec_preds, weights


class BifurcatedKnifeHead(nn.Module):
    """H33 Bifurcated Lit/Occluded 5.8 GHz Grazing Head (v1 Step-0 identity / v2 smooth sigmoid / v3 void-cliff)."""
    def __init__(self, width: int, knife_channels: int = 7, band58_v2: bool = False, band58_v3: bool = False):
        super().__init__()
        self.band58_v3 = bool(band58_v3)
        self.band58_v2 = bool(band58_v2 or self.band58_v3)
        self.base_moe = FourRegimeMoEHead(width, band58_v2=self.band58_v2, band58_v3=self.band58_v3)
        in_ch = width + knife_channels
        mid_ch = max(16, width // 2)
        self.head_lit_delta = nn.Sequential(nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.SiLU(), nn.Conv2d(mid_ch, 1, 1))
        self.head_occ_delta = nn.Sequential(nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.SiLU(), nn.Conv2d(mid_ch, 1, 1))
        self.head_occ_gate = nn.Sequential(nn.Conv2d(in_ch, mid_ch, 3, padding=1), nn.SiLU(), nn.Conv2d(mid_ch, 1, 1))
        if self.band58_v2:
            # Smooth sigmoid blend initialized at -1.5 (strictly non-zero gradient from Step 0!)
            self.h33_blend_logit = nn.Parameter(torch.tensor(-1.5))
            self._init_bias = 0.0
        else:
            # Legacy v1 zero-centered blend gate kept for strict checkpoint compatibility
            self.h33_blend_logit = nn.Parameter(torch.tensor(-2.0))
            self._init_bias = float(1.0 / (1.0 + math.exp(2.0)))

        for seq in (self.head_lit_delta, self.head_occ_delta, self.head_occ_gate):
            nn.init.zeros_(seq[-1].weight)
            nn.init.zeros_(seq[-1].bias)

        if self.band58_v3:
            self.void_aux_head = nn.Sequential(
                nn.Conv2d(width, mid_ch, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(mid_ch, 2, 1),
            )
            nn.init.zeros_(self.void_aux_head[-1].weight)
            nn.init.constant_(self.void_aux_head[-1].bias, -2.0)

            self.cliff_delta = nn.Sequential(
                nn.Conv2d(width + 2, mid_ch, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(mid_ch, 1, 1),
            )
            nn.init.zeros_(self.cliff_delta[-1].weight)
            nn.init.zeros_(self.cliff_delta[-1].bias)
            self.void_route_scale = nn.Parameter(torch.tensor(0.0))
            self.void_occ_scale = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        z: torch.Tensor,
        base_prior: torch.Tensor,
        clearance_m: torch.Tensor,
        mesh_frac_lit: torch.Tensor,
        knife_feats: torch.Tensor,
        live_415_pred: torch.Tensor | None = None,
        exp_58_res_clean: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        zf = z.float()
        void_logit = None
        void_prox_logit = None
        void_prox_prob = None
        cliff_corr = None
        shadow_logit_bias = None
        if self.band58_v3:
            v_out = self.void_aux_head(zf)
            void_logit = v_out[:, 0:1]
            void_prox_logit = v_out[:, 1:2]
            void_prob = torch.sigmoid(void_logit)
            void_prox_prob = torch.sigmoid(void_prox_logit)
            shadow_logit_bias = self.void_route_scale * void_prox_prob
            cliff_corr = void_prox_prob * (20.0 * self.cliff_delta(torch.cat([zf, void_prob, void_prox_prob], dim=1)))

        base_pred, spec_preds, weights = self.base_moe(
            z,
            base_prior,
            clearance_m,
            mesh_frac_lit,
            band=1,
            live_415_pred=live_415_pred,
            exp_58_res_clean=exp_58_res_clean,
            shadow_logit_bias=shadow_logit_bias,
        )
        base_4d = base_pred.unsqueeze(1)
        if live_415_pred is None:
            out_pred = (base_4d + cliff_corr).squeeze(1) if cliff_corr is not None else base_pred
            aux: dict[str, torch.Tensor] = {
                "pred_lit": base_pred,
                "pred_occ": base_pred,
                "prob_occ": torch.zeros_like(base_pred),
                "graz_window": torch.zeros_like(base_pred),
            }
            if void_logit is not None and void_prox_logit is not None:
                aux["void_logit"] = void_logit.squeeze(1)
                aux["void_prox_logit"] = void_prox_logit.squeeze(1)
            return out_pred, spec_preds, weights, aux

        kf = knife_feats.float()
        zk = torch.cat([zf, kf], dim=1)
        a415 = live_415_pred.detach().float()
        if a415.ndim == 3:
            a415 = a415.unsqueeze(1)

        pred_lit = (a415 + FSPL_DELTA_58_MINUS_415_DB) + 20.0 * self.head_lit_delta(zk)
        if self.band58_v2 and exp_58_res_clean is not None:
            base = base_prior.float()
            if base.ndim == 3:
                base = base.unsqueeze(1)
            e58 = exp_58_res_clean.float()
            if e58.ndim == 3:
                e58 = e58.unsqueeze(1)
            if self.band58_v3:
                occ_anchor = base + calibrated_shadow_delta_58(e58)
            else:
                occ_anchor = base + 20.0 * e58
        else:
            occ_anchor = 0.5 * spec_preds[:, 2:3] + 0.5 * spec_preds[:, 3:4]
        pred_occ = occ_anchor + 20.0 * self.head_occ_delta(zk)

        # kf layout (v1 7ch / v2 8ch):
        #   v1: [t_at_min, mid_ridge, horizon_58, c_min_3, c_drop_3, excess_415_norm, excess_415_grad]
        #   v2: [t_at_min_soft, mid_ridge_clean, horizon_58_clean, mesh_frac_lit_sig,
        #        c_drop_3, excess_415_norm, excess_415_grad, occ_prior_prob]
        t_at_min = kf[:, 0:1]
        c_drop_3 = kf[:, 4:5]
        excess_415_norm = kf[:, 5:6]
        c = clearance_m.float()

        prior_occ_logit = (
            3.5 * (excess_415_norm - 0.22)
            - 2.2 * (t_at_min - 0.60)
            + 1.2 * c_drop_3
            - 2.5 * (mesh_frac_lit.float() - 0.50)
            - 2.5 * (c - 0.18)
        )
        occ_logit = prior_occ_logit + self.head_occ_gate(zk)
        if void_prox_prob is not None:
            occ_logit = occ_logit + self.void_occ_scale * void_prox_prob
        prob_occ = torch.sigmoid(occ_logit)
        pred_h33 = (1.0 - prob_occ) * pred_lit + prob_occ * pred_occ

        # True C^1 cubic Hermite grazing window over [-0.45, 1.35 m]
        graz_window = hermite_smoothstep(c, -0.45, -0.15) * (1.0 - hermite_smoothstep(c, 0.95, 1.35))
        if self.band58_v2:
            alpha_h33 = torch.sigmoid(self.h33_blend_logit)
        else:
            alpha_h33 = ((torch.sigmoid(self.h33_blend_logit) - self._init_bias) / (1.0 - self._init_bias)).clamp(0.0, 1.0)
        w_mix = graz_window * alpha_h33

        blended = (1.0 - w_mix) * base_4d + w_mix * pred_h33
        if cliff_corr is not None:
            blended = blended + cliff_corr
        final_pred = blended.squeeze(1)
        aux = {
            "pred_lit": pred_lit.squeeze(1),
            "pred_occ": pred_occ.squeeze(1),
            "prob_occ": prob_occ.squeeze(1),
            "occ_logit": occ_logit.squeeze(1),
            "graz_window": graz_window.squeeze(1),
        }
        if void_logit is not None and void_prox_logit is not None:
            aux["void_logit"] = void_logit.squeeze(1)
            aux["void_prox_logit"] = void_prox_logit.squeeze(1)
        return final_pred, spec_preds, weights, aux


# =========================================================================
# 3. Clean Separate Wide ResUNet (`Sep56`, Band 0 = 415 MHz, Band 1 = 5.8 GHz)
# =========================================================================

class LunarSepResUNet(nn.Module):
    """Clean, S1-free Separate Wide ResUNet (`width=56`) with hoisted physics interface.

    - `band=0` (415 MHz, `band415_v2=False`): takes the 46-ch static `PhysicsBundle` -> `FourRegimeMoEHead`.
    - `band=0` (415 MHz, `band415_v2=True`): 44 non-dup static `feats` + 4-ch `band415_extra`
      (48 ch, zero duplicates) -> `FourRegimeMoEHead` with `mesh_frac_lit_sig` and 415 shadow anchor.
    - `band=1` (5.8 GHz, `band58_v2=False`): 46-ch static `PhysicsBundle` + 7-ch live 415/crest
      knife features (53 ch) -> legacy v1 `BifurcatedKnifeHead`.
    - `band=1` (5.8 GHz, `band58_v2=True`): 44 non-dup static `feats` + 7-ch `band58_extra` +
      5 unique clean knife features (56 ch, zero duplicates) -> v2 `BifurcatedKnifeHead` (8 knife ch).
    """
    def __init__(
        self,
        band: int,
        width: int = 56,
        use_polar: bool = True,
        band58_v2: bool = False,
        band415_v2: bool = False,
        band58_v3: bool = False,
        use_axial: bool = False,
    ):
        super().__init__()
        if band not in (0, 1):
            raise ValueError(f"band must be 0 (415 MHz) or 1 (5.8 GHz), got {band}")
        self.band = band
        self.width = width
        self.use_polar = use_polar
        self.use_axial = bool(use_axial)
        self.band58_v3 = bool(band58_v3) if band == 1 else False
        self.band58_v2 = bool(band58_v2 or self.band58_v3) if band == 1 else False
        self.band415_v2 = bool(band415_v2) if band == 0 else False

        if band == 0:
            if self.band415_v2:
                # 44 non-dup feats (dropping ch 34/35 hard t_at_min & raw horizon_58) + 4 band415_extra
                in_ch = (LunarPhysicsExtractor.OUT_CHANNELS - 2) + 4
            else:
                in_ch = LunarPhysicsExtractor.OUT_CHANNELS
        elif self.band58_v2:
            # 44 non-dup feats (dropping ch 34/35 hard t_at_min & raw horizon_58) + 7 band58_extra + 5 unique knife
            in_ch = (LunarPhysicsExtractor.OUT_CHANNELS - 2) + 7 + 5
        else:
            in_ch = LunarPhysicsExtractor.OUT_CHANNELS + 7

        self.stem = GroupedSEStem(in_ch, out_width=width)
        self.e1 = ResConvBlock(width, width * 2)
        if use_polar:
            self.polar_branch = RegimeGatedPolarBranch(width * 2, n_theta=192, n_rho=128)
        self.e2 = ResConvBlock(width * 2, width * 4, dilation=2)
        self.spec2 = FullSpectrumMixingBlock2D(width * 4, modes_h=16, modes_w=16)

        self.bottom = ResConvBlock(width * 4, width * 6, dilation=2)
        self.aspp_bot = ASPPBottleneck(width * 6)
        self.spec_bot = FullSpectrumMixingBlock2D(width * 6, modes_h=12, modes_w=12)
        if self.use_axial:
            bot_ch = width * 6
            axial_heads = next(h for h in (8, 6, 4, 3, 2, 1) if bot_ch % h == 0)
            self.axial_bot = SymmetricAxialAttention2D(bot_ch, num_heads=axial_heads, max_len=32)

        self.d2 = ResConvBlock(width * 10, width * 4)
        self.d1 = ResConvBlock(width * 6, width * 2)
        if self.band58_v3:
            self.void_up1 = VoidGatedUpsample(width * 2)
        self.d0 = ResConvBlock(width * 3, width)

        if band == 0:
            self.head = FourRegimeMoEHead(width, band415_v2=self.band415_v2)
        elif self.band58_v2:
            self.head = BifurcatedKnifeHead(width, knife_channels=8, band58_v2=True, band58_v3=self.band58_v3)
        else:
            self.head = BifurcatedKnifeHead(width, knife_channels=7, band58_v2=False, band58_v3=False)

    @staticmethod
    def build_knife_features(
        bundle: PhysicsBundle, live_415_pred: torch.Tensor | None
    ) -> torch.Tensor:
        """Build 7-ch grazing & cross-band features: 5 static crest + 2 live-415 excess/grad."""
        p415 = bundle.prior[:, 0:1].float()
        if live_415_pred is None:
            # Analytical Expected-Sionna 415 fallback if called standalone without live 415
            excess_415 = bundle.feats[:, -3:-2].float() * 20.0
        else:
            a415 = live_415_pred.detach().float()
            if a415.ndim == 3:
                a415 = a415.unsqueeze(1)
            excess_415 = a415 - p415
        excess_norm = (excess_415 / 20.0).clamp(-1.0, 3.5)
        gy_ex, gx_ex = central_gradients(excess_415)
        grad_norm = (torch.hypot(gy_ex, gx_ex) / 10.0).clamp(0.0, 3.0)
        return torch.cat([bundle.crest_static.float(), excess_norm, grad_norm], dim=1)

    @staticmethod
    def build_knife_features_v2(
        bundle: PhysicsBundle, live_415_pred: torch.Tensor | None
    ) -> torch.Tensor:
        """Build 8-ch clean band58-v2 grazing & cross-band features including `occ_prior_prob`."""
        if bundle.band58_extra is None:
            raise ValueError("band58_v2=True requires bundle.band58_extra (7 scalar channels)")
        extra = bundle.band58_extra.float()
        horizon_58_clean = extra[:, 2:3]
        t_at_min_soft = extra[:, 3:4]
        mesh_frac_lit_sig = extra[:, 4:5]
        opaque_58_soft = extra[:, 5:6]
        c_m = bundle.clearance_m.float()

        mid_ridge_clean = (
            torch.exp(-((t_at_min_soft - 0.50) / 0.22).square())
            * (1.0 - hermite_smoothstep(c_m, 0.35, 1.05))
        )
        c_drop_3_norm = bundle.crest_static[:, 4:5].float()

        p415 = bundle.prior[:, 0:1].float()
        if live_415_pred is None:
            excess_415 = bundle.feats[:, -3:-2].float() * 20.0
        else:
            a415 = live_415_pred.detach().float()
            if a415.ndim == 3:
                a415 = a415.unsqueeze(1)
            excess_415 = a415 - p415
        excess_norm = (excess_415 / 20.0).clamp(-1.0, 3.5)
        gy_ex, gx_ex = central_gradients(excess_415)
        grad_norm = (torch.hypot(gy_ex, gx_ex) / 10.0).clamp(0.0, 3.0)

        # Physics-seeded 5.8 GHz sub-pixel occlusion prior probability in [0, 1]
        occ_prior_logit = (
            2.2 * ((excess_415 - 4.5) / 5.0)
            - 2.4 * (t_at_min_soft - 0.62)
            + 1.4 * c_drop_3_norm
            - 2.0 * (c_m - 0.20)
            + 1.5 * ((1.0 - mesh_frac_lit_sig) - 0.50)
            + 1.2 * (opaque_58_soft - 0.50)
            - 0.8 * horizon_58_clean
        )
        occ_prior_prob = torch.sigmoid(occ_prior_logit)

        return torch.cat(
            [
                t_at_min_soft,
                mid_ridge_clean,
                horizon_58_clean,
                mesh_frac_lit_sig,
                c_drop_3_norm,
                excess_norm,
                grad_norm,
                occ_prior_prob,
            ],
            dim=1,
        )

    def forward_from_features(
        self,
        bundle: PhysicsBundle,
        live_415_pred: torch.Tensor | None = None,
        return_aux: bool = False,
        rot_k: int = 0,
        flip_h: bool = False,
        d4_views: list[tuple[bool, int]] | None = None,
    ):
        feats = bundle.feats
        knife_feats = None
        if self.band == 1:
            if self.band58_v2:
                if bundle.band58_extra is None:
                    raise ValueError("LunarSepResUNet(band=1, band58_v2=True) requires bundle.band58_extra")
                knife_feats = self.build_knife_features_v2(bundle, live_415_pred)
                # Drop legacy feats ch 34 (hard t_at_min) & 35 (raw horizon_58); avoid duplicating clean channels
                stem_in = torch.cat(
                    [
                        feats[:, :34],
                        feats[:, 36:],
                        bundle.band58_extra,
                        knife_feats[:, 1:2],
                        knife_feats[:, 4:8],
                    ],
                    dim=1,
                )
            else:
                knife_feats = self.build_knife_features(bundle, live_415_pred)
                stem_in = torch.cat([feats, knife_feats], dim=1)
        else:
            if self.band415_v2:
                if bundle.band415_extra is None:
                    raise ValueError("LunarSepResUNet(band=0, band415_v2=True) requires bundle.band415_extra")
                # Drop legacy feats ch 34 (hard t_at_min) & 35 (raw horizon_58); append 4-ch clean band415_extra
                stem_in = torch.cat([feats[:, :34], feats[:, 36:], bundle.band415_extra], dim=1)
            else:
                stem_in = feats

        a = self.stem(stem_in)
        b = self.e1(F.avg_pool2d(a, 2))
        if self.use_polar:
            b = self.polar_branch(
                b, feats[:, 2:3], feats[:, 3:4], bundle.clearance_m, tx_sub_rc=bundle.tx_sub_rc
            )

        c = self.spec2(self.e2(F.avg_pool2d(b, 2)), rot_k=rot_k, flip_h=flip_h, d4_views=d4_views)
        z = self.spec_bot(self.aspp_bot(self.bottom(F.avg_pool2d(c, 2))), rot_k=rot_k, flip_h=flip_h, d4_views=d4_views)
        if self.use_axial:
            z = self.axial_bot(z)

        z = self.d2(torch.cat((F.interpolate(z, size=c.shape[-2:], mode="bilinear", align_corners=False), c), dim=1))
        z = self.d1(torch.cat((F.interpolate(z, size=b.shape[-2:], mode="bilinear", align_corners=False), b), dim=1))
        void_logit_low = None
        if self.band58_v3:
            z_up, void_logit_low = self.void_up1(z, size=a.shape[-2:])
            z = self.d0(torch.cat((z_up, a), dim=1))
        else:
            z = self.d0(torch.cat((F.interpolate(z, size=a.shape[-2:], mode="bilinear", align_corners=False), a), dim=1))

        # Anchor smoothly on FSPL prior (zero S1 dependency!)
        base_prior = bundle.prior[:, self.band : self.band + 1]
        if self.band == 0:
            if self.band415_v2:
                extra4 = bundle.band415_extra
                assert extra4 is not None
                pred, spec_preds, weights = self.head(
                    z,
                    base_prior,
                    bundle.clearance_m,
                    extra4[:, 2:3],
                    band=0,
                    exp_415_res=feats[:, -3:-2],
                )
            else:
                pred, spec_preds, weights = self.head(
                    z, base_prior, bundle.clearance_m, bundle.mesh_frac_lit, band=0
                )
            if return_aux:
                return pred, spec_preds, weights, {}
            return pred

        if self.band58_v2:
            extra = bundle.band58_extra
            assert extra is not None
            pred, spec_preds, weights, aux = self.head(
                z,
                base_prior,
                bundle.clearance_m,
                extra[:, 4:5],
                knife_feats,
                live_415_pred=live_415_pred,
                exp_58_res_clean=extra[:, 6:7],
            )
            if void_logit_low is not None:
                aux["void_logit_low"] = void_logit_low
        else:
            pred, spec_preds, weights, aux = self.head(
                z, base_prior, bundle.clearance_m, bundle.mesh_frac_lit, knife_feats, live_415_pred=live_415_pred
            )
        if return_aux:
            return pred, spec_preds, weights, aux
        return pred

    @torch.inference_mode()
    def predict_tta(
        self,
        bundle: PhysicsBundle,
        tta_mode: str = "4x",
        live_415_pred: torch.Tensor | None = None,
        use_bf16: bool = True,
        return_gates: bool = False,
    ):
        """Fast hoisted D4 TTA (computes physics ONCE, batches all D4 views into ONE GPU call)."""
        if tta_mode == "1x":
            views = [(False, 0)]
        elif tta_mode == "2x":
            views = list(D4_SUBGROUP_2)
        elif tta_mode == "4x":
            views = list(D4_SUBGROUP_4)
        elif tta_mode == "8x":
            views = list(D4_SYMMETRIES)
        else:
            raise ValueError(f"Unknown tta_mode={tta_mode!r}; choose '1x', '2x', '4x', or '8x'")

        B = bundle.feats.shape[0]
        H, W = bundle.feats.shape[-2], bundle.feats.shape[-1]
        device = bundle.feats.device
        amp_enabled = use_bf16 and device.type in ("cuda", "xpu")

        if len(views) == 1:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                if return_gates:
                    pred, _, gates, _ = self.forward_from_features(
                        bundle, live_415_pred=live_415_pred, return_aux=True
                    )
                    return pred.float(), gates.float()
                return self.forward_from_features(bundle, live_415_pred=live_415_pred).float()

        # Stack all K D4 views into a single GPU batch for maximum Tensor Core utilization!
        sub_bundles = [bundle.apply_d4(fh, rk) for fh, rk in views]
        cat_bundle = PhysicsBundle(
            feats=torch.cat([sb.feats for sb in sub_bundles], dim=0),
            prior=torch.cat([sb.prior for sb in sub_bundles], dim=0),
            clearance_m=torch.cat([sb.clearance_m for sb in sub_bundles], dim=0),
            mesh_frac_lit=torch.cat([sb.mesh_frac_lit for sb in sub_bundles], dim=0),
            crest_static=torch.cat([sb.crest_static for sb in sub_bundles], dim=0),
            band58_extra=(
                torch.cat([sb.band58_extra for sb in sub_bundles], dim=0)
                if bundle.band58_extra is not None
                else None
            ),
            band415_extra=(
                torch.cat([sb.band415_extra for sb in sub_bundles], dim=0)
                if bundle.band415_extra is not None
                else None
            ),
            tx_sub_rc=(
                torch.cat([sb.tx_sub_rc for sb in sub_bundles], dim=0)
                if bundle.tx_sub_rc is not None
                else None
            ),
        )
        cat_live415 = None
        if live_415_pred is not None:
            l4 = live_415_pred.unsqueeze(1) if live_415_pred.ndim == 3 else live_415_pred
            cat_live415 = torch.cat([apply_d4_spatial(l4, fh, rk) for fh, rk in views], dim=0)

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if return_gates:
                preds_cat, _, gates_cat, _ = self.forward_from_features(
                    cat_bundle, live_415_pred=cat_live415, return_aux=True, d4_views=views
                )
                preds_cat = preds_cat.float()
                gates_cat = gates_cat.float()
            else:
                preds_cat = self.forward_from_features(
                    cat_bundle, live_415_pred=cat_live415, d4_views=views
                ).float()
                gates_cat = None

        # Invert each D4 view and average in dB (Bayes-optimal for dB MSE!)
        acc = torch.zeros((B, H, W), device=device, dtype=torch.float32)
        g_acc = torch.zeros((B, 4, H, W), device=device, dtype=torch.float32) if return_gates else None
        for idx, (fh, rk) in enumerate(views):
            p_i = preds_cat[idx * B : (idx + 1) * B].unsqueeze(1)
            acc = acc + invert_d4_spatial(p_i, fh, rk).squeeze(1)
            if g_acc is not None and gates_cat is not None:
                g_i = gates_cat[idx * B : (idx + 1) * B]
                g_acc = g_acc + invert_d4_spatial(g_i, fh, rk)
        inv_k = 1.0 / float(len(views))
        if g_acc is not None:
            return acc * inv_k, g_acc * inv_k
        return acc * inv_k


# =========================================================================
# 3b. Orthogonal Family B: ConvNeXt-Axial UNet (`convnext_axial`) & Factory
# =========================================================================

MODEL_ARCHS: tuple[str, ...] = (
    "sep_resunet",
    "convnext_axial",
    "joint_dualdec",
    "convnext_tiny_pretrained",
    "resnet50_pretrained",
)
PRETRAINED_ARCHS: tuple[str, ...] = ("convnext_tiny_pretrained", "resnet50_pretrained")


class ConvNeXtBlock2D(nn.Module):
    """7x7 depthwise ConvNeXt block with channels-first LayerNorm (GroupNorm(1, C)) and LayerScale."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0, layer_scale_init: float = 1e-2):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=True)
        self.norm = nn.GroupNorm(1, dim)
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv2(F.gelu(self.pwconv1(h)))
        return x + self.gamma * h


class SymmetricAxialAttention2D(nn.Module):
    """Exact D4-equivariant parallel shared-weight Row + Column Multi-Head Self-Attention.

    Uses shared `qkv`, shared `proj`, and a symmetric 1D relative-distance bias table indexed solely
    by `|i - j|` so horizontal/vertical flips and `rot90` row<->col swaps are strictly equivariant.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        max_len: int = 64,
        layer_scale_init: float = 1e-2,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.max_len = max_len

        self.norm = nn.GroupNorm(1, dim)
        self.qkv = nn.Conv2d(dim, 3 * dim, kernel_size=1)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        self.rel_bias = nn.Parameter(torch.zeros(num_heads, max_len))
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale_init)))

    def _rel_pos_bias(self, length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(length, device=device)
        dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).abs().clamp_max(self.max_len - 1)
        return self.rel_bias[:, dist].to(dtype=dtype).unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        nh, hd = self.num_heads, self.head_dim

        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        bias_h = self._rel_pos_bias(H, x.device, q.dtype)
        bias_w = bias_h if W == H else self._rel_pos_bias(W, x.device, q.dtype)

        q_h = q.view(B, nh, hd, H, W).permute(0, 4, 1, 3, 2).reshape(B * W, nh, H, hd)
        k_h = k.view(B, nh, hd, H, W).permute(0, 4, 1, 3, 2).reshape(B * W, nh, H, hd)
        v_h = v.view(B, nh, hd, H, W).permute(0, 4, 1, 3, 2).reshape(B * W, nh, H, hd)
        attn_h = F.scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=bias_h)
        attn_h = attn_h.view(B, W, nh, H, hd).permute(0, 2, 4, 3, 1).reshape(B, C, H, W)

        q_w = q.view(B, nh, hd, H, W).permute(0, 3, 1, 4, 2).reshape(B * H, nh, W, hd)
        k_w = k.view(B, nh, hd, H, W).permute(0, 3, 1, 4, 2).reshape(B * H, nh, W, hd)
        v_w = v.view(B, nh, hd, H, W).permute(0, 3, 1, 4, 2).reshape(B * H, nh, W, hd)
        attn_w = F.scaled_dot_product_attention(q_w, k_w, v_w, attn_mask=bias_w)
        attn_w = attn_w.view(B, H, nh, W, hd).permute(0, 2, 4, 1, 3).reshape(B, C, H, W)

        return x + self.gamma * self.proj(0.5 * (attn_h + attn_w))


class LunarConvNeXtAxialUNet(nn.Module):
    """Orthogonal Family B (`convnext_axial`) sharing the exact hoisted `PhysicsBundle` & head contract.

    Replaces `LunarSepResUNet`'s 3x3 SE-ResBlocks + Polar + FFT branches with 7x7 depthwise ConvNeXt
    blocks (`[w, 2w, 4w, 6w]`, `mlp_ratio=4`) and exact D4-equivariant `SymmetricAxialAttention2D`
    at 64x64 and 32x32, while exposing identical `forward_from_features`, `forward_train`, `forward`,
    and `predict_tta` interfaces for seamless mixed-family `LunarEnsemblePipeline` inference.
    """

    def __init__(
        self,
        band: int,
        width: int = 64,
        use_polar: bool = False,
        band58_v2: bool = False,
        band415_v2: bool = False,
        band58_v3: bool = False,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        if band not in (0, 1):
            raise ValueError(f"band must be 0 (415 MHz) or 1 (5.8 GHz), got {band}")
        self.band = band
        self.width = width
        self.use_polar = bool(use_polar)
        self.band58_v3 = bool(band58_v3) if band == 1 else False
        self.band58_v2 = bool(band58_v2 or self.band58_v3) if band == 1 else False
        self.band415_v2 = bool(band415_v2) if band == 0 else False

        if band == 0:
            if self.band415_v2:
                in_ch = (LunarPhysicsExtractor.OUT_CHANNELS - 2) + 4
            else:
                in_ch = LunarPhysicsExtractor.OUT_CHANNELS
        elif self.band58_v2:
            in_ch = (LunarPhysicsExtractor.OUT_CHANNELS - 2) + 7 + 5
        else:
            in_ch = LunarPhysicsExtractor.OUT_CHANNELS + 7

        w0, w1, w2, w3 = width, width * 2, width * 4, width * 6

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w0, kernel_size=3, padding=1),
            nn.GroupNorm(1, w0),
            nn.GELU(),
        )
        self.enc0 = nn.Sequential(
            ConvNeXtBlock2D(w0, mlp_ratio=mlp_ratio),
            ConvNeXtBlock2D(w0, mlp_ratio=mlp_ratio),
        )
        self.down1 = nn.Conv2d(w0, w1, kernel_size=2, stride=2)
        self.enc1 = nn.Sequential(
            ConvNeXtBlock2D(w1, mlp_ratio=mlp_ratio),
            ConvNeXtBlock2D(w1, mlp_ratio=mlp_ratio),
        )
        self.down2 = nn.Conv2d(w1, w2, kernel_size=2, stride=2)
        self.enc2 = nn.Sequential(
            ConvNeXtBlock2D(w2, mlp_ratio=mlp_ratio),
            ConvNeXtBlock2D(w2, mlp_ratio=mlp_ratio),
            SymmetricAxialAttention2D(w2, num_heads=8, max_len=64),
        )
        self.down3 = nn.Conv2d(w2, w3, kernel_size=2, stride=2)
        self.bot = nn.Sequential(
            ConvNeXtBlock2D(w3, mlp_ratio=mlp_ratio),
            ConvNeXtBlock2D(w3, mlp_ratio=mlp_ratio),
            SymmetricAxialAttention2D(w3, num_heads=8, max_len=32),
            ConvNeXtBlock2D(w3, mlp_ratio=mlp_ratio),
            ConvNeXtBlock2D(w3, mlp_ratio=mlp_ratio),
        )

        self.dec2_fuse = nn.Conv2d(w3 + w2, w2, kernel_size=1)
        self.dec2 = nn.Sequential(
            ConvNeXtBlock2D(w2, mlp_ratio=mlp_ratio),
            ConvNeXtBlock2D(w2, mlp_ratio=mlp_ratio),
            SymmetricAxialAttention2D(w2, num_heads=8, max_len=64),
        )
        self.dec1_fuse = nn.Conv2d(w2 + w1, w1, kernel_size=1)
        self.dec1 = nn.Sequential(
            ConvNeXtBlock2D(w1, mlp_ratio=mlp_ratio),
            ConvNeXtBlock2D(w1, mlp_ratio=mlp_ratio),
        )
        if self.band58_v3:
            self.void_up1 = VoidGatedUpsample(w1)
        self.dec0_fuse = nn.Conv2d(w1 + w0, w0, kernel_size=1)
        self.dec0 = nn.Sequential(
            ConvNeXtBlock2D(w0, mlp_ratio=mlp_ratio),
            ConvNeXtBlock2D(w0, mlp_ratio=mlp_ratio),
        )
        if self.use_polar:
            self.polar_branch = RegimeGatedPolarBranch(w0, n_theta=128, n_rho=96)

        if band == 0:
            self.head = FourRegimeMoEHead(w0, band415_v2=self.band415_v2)
        elif self.band58_v2:
            self.head = BifurcatedKnifeHead(w0, knife_channels=8, band58_v2=True, band58_v3=self.band58_v3)
        else:
            self.head = BifurcatedKnifeHead(w0, knife_channels=7, band58_v2=False, band58_v3=False)

    def forward_from_features(
        self,
        bundle: PhysicsBundle,
        live_415_pred: torch.Tensor | None = None,
        return_aux: bool = False,
        rot_k: int = 0,
        flip_h: bool = False,
        d4_views: list[tuple[bool, int]] | None = None,
    ):
        feats = bundle.feats
        knife_feats = None
        if self.band == 1:
            if self.band58_v2:
                if bundle.band58_extra is None:
                    raise ValueError("LunarConvNeXtAxialUNet(band=1, band58_v2=True) requires bundle.band58_extra")
                knife_feats = LunarSepResUNet.build_knife_features_v2(bundle, live_415_pred)
                stem_in = torch.cat(
                    [
                        feats[:, :34],
                        feats[:, 36:],
                        bundle.band58_extra,
                        knife_feats[:, 1:2],
                        knife_feats[:, 4:8],
                    ],
                    dim=1,
                )
            else:
                knife_feats = LunarSepResUNet.build_knife_features(bundle, live_415_pred)
                stem_in = torch.cat([feats, knife_feats], dim=1)
        else:
            if self.band415_v2:
                if bundle.band415_extra is None:
                    raise ValueError("LunarConvNeXtAxialUNet(band=0, band415_v2=True) requires bundle.band415_extra")
                stem_in = torch.cat([feats[:, :34], feats[:, 36:], bundle.band415_extra], dim=1)
            else:
                stem_in = feats

        a = self.enc0(self.stem(stem_in))
        b = self.enc1(self.down1(a))
        c = self.enc2(self.down2(b))
        z = self.bot(self.down3(c))

        z = self.dec2(self.dec2_fuse(torch.cat((F.interpolate(z, size=c.shape[-2:], mode="bilinear", align_corners=False), c), dim=1)))
        z = self.dec1(self.dec1_fuse(torch.cat((F.interpolate(z, size=b.shape[-2:], mode="bilinear", align_corners=False), b), dim=1)))
        void_logit_low = None
        if self.band58_v3:
            z_up, void_logit_low = self.void_up1(z, size=a.shape[-2:])
            z = self.dec0(self.dec0_fuse(torch.cat((z_up, a), dim=1)))
        else:
            z = self.dec0(self.dec0_fuse(torch.cat((F.interpolate(z, size=a.shape[-2:], mode="bilinear", align_corners=False), a), dim=1)))
        if self.use_polar:
            z = self.polar_branch(
                z, feats[:, 2:3], feats[:, 3:4], bundle.clearance_m, tx_sub_rc=bundle.tx_sub_rc
            )

        base_prior = bundle.prior[:, self.band : self.band + 1]
        if self.band == 0:
            if self.band415_v2:
                extra4 = bundle.band415_extra
                assert extra4 is not None
                pred, spec_preds, weights = self.head(
                    z,
                    base_prior,
                    bundle.clearance_m,
                    extra4[:, 2:3],
                    band=0,
                    exp_415_res=feats[:, -3:-2],
                )
            else:
                pred, spec_preds, weights = self.head(
                    z, base_prior, bundle.clearance_m, bundle.mesh_frac_lit, band=0
                )
            if return_aux:
                return pred, spec_preds, weights, {}
            return pred

        if self.band58_v2:
            extra = bundle.band58_extra
            assert extra is not None
            pred, spec_preds, weights, aux = self.head(
                z,
                base_prior,
                bundle.clearance_m,
                extra[:, 4:5],
                knife_feats,
                live_415_pred=live_415_pred,
                exp_58_res_clean=extra[:, 6:7],
            )
            if void_logit_low is not None:
                aux["void_logit_low"] = void_logit_low
        else:
            pred, spec_preds, weights, aux = self.head(
                z, base_prior, bundle.clearance_m, bundle.mesh_frac_lit, knife_feats, live_415_pred=live_415_pred
            )
        if return_aux:
            return pred, spec_preds, weights, aux
        return pred

    def forward_train(
        self,
        bundle: PhysicsBundle,
        live_415_pred: torch.Tensor | None = None,
        rot_k: int = 0,
        flip_h: bool = False,
    ):
        return self.forward_from_features(
            bundle, live_415_pred=live_415_pred, return_aux=True, rot_k=rot_k, flip_h=flip_h
        )

    def forward(
        self,
        bundle: PhysicsBundle,
        live_415_pred: torch.Tensor | None = None,
        return_aux: bool = False,
        rot_k: int = 0,
        flip_h: bool = False,
        d4_views: list[tuple[bool, int]] | None = None,
    ):
        return self.forward_from_features(
            bundle,
            live_415_pred=live_415_pred,
            return_aux=return_aux,
            rot_k=rot_k,
            flip_h=flip_h,
            d4_views=d4_views,
        )

    @torch.inference_mode()
    def predict_tta(
        self,
        bundle: PhysicsBundle,
        tta_mode: str = "4x",
        live_415_pred: torch.Tensor | None = None,
        use_bf16: bool = True,
        return_gates: bool = False,
    ):
        return LunarSepResUNet.predict_tta(
            self,
            bundle,
            tta_mode=tta_mode,
            live_415_pred=live_415_pred,
            use_bf16=use_bf16,
            return_gates=return_gates,
        )


class CrossBandGate(nn.Module):
    """Lightweight D4-equivariant 1x1 cross-band feature injection with small LayerScale gamma."""

    def __init__(self, channels: int, gamma_init: float = 1e-2):
        super().__init__()
        groups = 8 if channels % 8 == 0 else 4
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(groups, channels)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), float(gamma_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gamma * F.silu(self.norm(self.proj(x)))


class LunarJointDualDecUNet(nn.Module):
    """Orthogonal Family C (`joint_dualdec`): shared encoder + coupled multi-scale 415/5.8 decoders.

    Consumes the exact hoisted `PhysicsBundle` (`feats` 46 + `band415_extra` 4 + `band58_extra` 7 = 57 ch)
    in ONE pass, decodes 415 MHz (`dec415_{2,1,0}` + `head_415`), and couples 5.8 GHz (`dec58_{2,1,0}`) via
    multi-scale D4-equivariant `1x1` cross-band gates plus live detached 415 knife/anchor conditioning
    and `VoidGatedUpsample` (`band58_v3`).
    """

    def __init__(
        self,
        band: int = -1,
        width: int = 64,
        use_polar: bool = True,
        band58_v2: bool = True,
        band415_v2: bool = True,
        band58_v3: bool = True,
    ):
        super().__init__()
        if band != -1:
            raise ValueError(f"LunarJointDualDecUNet requires band=-1 (joint), got {band}")
        self.band = -1
        self.width = width
        self.use_polar = bool(use_polar)
        self.band415_v2 = bool(band415_v2)
        self.band58_v3 = bool(band58_v3)
        self.band58_v2 = bool(band58_v2 or self.band58_v3)

        in_ch = LunarPhysicsExtractor.OUT_CHANNELS + 4 + 7  # 46 + 4 + 7 = 57
        w0, w1, w2, w3 = width, width * 2, width * 3, width * 4
        g0 = 8 if w0 % 8 == 0 else 4

        # Shared 4-stage encoder [w, 2w, 3w, 4w]
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, w0, kernel_size=3, padding=1),
            nn.GroupNorm(g0, w0),
            nn.SiLU(),
        )
        self.enc0 = nn.Sequential(
            ResConvBlock(w0, w0, use_se=True),
            ResConvBlock(w0, w0, use_se=True),
        )
        self.enc1 = nn.Sequential(
            ResConvBlock(w0, w1, use_se=True),
            ResConvBlock(w1, w1, use_se=True),
        )
        self.enc2 = nn.Sequential(
            ResConvBlock(w1, w2, dilation=2, use_se=True),
            ResConvBlock(w2, w2, use_se=True),
        )
        self.bot = nn.Sequential(
            ResConvBlock(w2, w3, dilation=2, use_se=True),
            ASPPBottleneck(w3),
            SymmetricAxialAttention2D(w3, num_heads=8, max_len=32),
            ResConvBlock(w3, w3, use_se=True),
        )

        # 415 MHz Decoder
        self.dec415_2 = nn.Sequential(
            ResConvBlock(w3 + w2, w2, use_se=True),
            ResConvBlock(w2, w2, use_se=True),
        )
        self.dec415_1 = nn.Sequential(
            ResConvBlock(w2 + w1, w1, use_se=True),
            ResConvBlock(w1, w1, use_se=True),
        )
        self.dec415_0 = ResConvBlock(w1 + w0, w0, use_se=True)
        if self.use_polar:
            self.polar_415 = RegimeGatedPolarBranch(w0, n_theta=128, n_rho=96)
        self.head_415 = FourRegimeMoEHead(w0, band415_v2=self.band415_v2)

        # Coupled 5.8 GHz Decoder
        knife_ch = 8 if self.band58_v2 else 7
        self.dec58_2 = nn.Sequential(
            ResConvBlock(w3 + w2, w2, use_se=True),
            ResConvBlock(w2, w2, use_se=True),
        )
        self.cross_gate_2 = CrossBandGate(w2)
        self.dec58_1 = nn.Sequential(
            ResConvBlock(w2 + w1, w1, use_se=True),
            ResConvBlock(w1, w1, use_se=True),
        )
        self.cross_gate_1 = CrossBandGate(w1)
        if self.band58_v3:
            self.void_up1 = VoidGatedUpsample(w1)
        self.dec58_0 = ResConvBlock(w1 + w0 + knife_ch, w0, use_se=True)
        self.cross_gate_0 = CrossBandGate(w0)
        if self.use_polar:
            self.polar_58 = RegimeGatedPolarBranch(w0, n_theta=128, n_rho=96)
        self.head_58 = BifurcatedKnifeHead(
            w0, knife_channels=knife_ch, band58_v2=self.band58_v2, band58_v3=self.band58_v3
        )

    def _forward_core(self, bundle: PhysicsBundle):
        feats = bundle.feats
        B, _, H, W = feats.shape
        extra4 = bundle.band415_extra if bundle.band415_extra is not None else feats.new_zeros((B, 4, H, W))
        extra58 = bundle.band58_extra if bundle.band58_extra is not None else feats.new_zeros((B, 7, H, W))
        stem_in = torch.cat([feats, extra4, extra58], dim=1)

        a = self.enc0(self.stem(stem_in))
        b = self.enc1(F.avg_pool2d(a, 2))
        c = self.enc2(F.avg_pool2d(b, 2))
        z = self.bot(F.avg_pool2d(c, 2))

        # 415 MHz decoding path
        d415_2 = self.dec415_2(
            torch.cat((F.interpolate(z, size=c.shape[-2:], mode="bilinear", align_corners=False), c), dim=1)
        )
        d415_1 = self.dec415_1(
            torch.cat((F.interpolate(d415_2, size=b.shape[-2:], mode="bilinear", align_corners=False), b), dim=1)
        )
        d415_0 = self.dec415_0(
            torch.cat((F.interpolate(d415_1, size=a.shape[-2:], mode="bilinear", align_corners=False), a), dim=1)
        )
        if self.use_polar:
            d415_0 = self.polar_415(
                d415_0, feats[:, 2:3], feats[:, 3:4], bundle.clearance_m, tx_sub_rc=bundle.tx_sub_rc
            )
        base_prior_415 = bundle.prior[:, 0:1]
        if self.band415_v2 and bundle.band415_extra is not None:
            pred_415, spec_415, _ = self.head_415(
                d415_0,
                base_prior_415,
                bundle.clearance_m,
                extra4[:, 2:3],
                band=0,
                exp_415_res=feats[:, -3:-2],
            )
        else:
            pred_415, spec_415, _ = self.head_415(
                d415_0,
                base_prior_415,
                bundle.clearance_m,
                bundle.mesh_frac_lit,
                band=0,
                exp_415_res=feats[:, -3:-2] if self.band415_v2 else None,
            )
        aux_415: dict[str, torch.Tensor] = {}

        # Coupled 5.8 GHz decoding path (multi-scale cross-band gates + detached live 415 conditioning)
        d58_2 = self.dec58_2(
            torch.cat((F.interpolate(z, size=c.shape[-2:], mode="bilinear", align_corners=False), c), dim=1)
        )
        d58_2 = d58_2 + self.cross_gate_2(d415_2)

        d58_1 = self.dec58_1(
            torch.cat((F.interpolate(d58_2, size=b.shape[-2:], mode="bilinear", align_corners=False), b), dim=1)
        )
        d58_1 = d58_1 + self.cross_gate_1(d415_1)

        void_logit_low = None
        if self.band58_v3:
            z58_up, void_logit_low = self.void_up1(d58_1, size=a.shape[-2:])
        else:
            z58_up = F.interpolate(d58_1, size=a.shape[-2:], mode="bilinear", align_corners=False)

        live_415 = pred_415.detach()
        if self.band58_v2:
            b_eff = (
                bundle
                if bundle.band58_extra is not None
                else PhysicsBundle(
                    feats=bundle.feats,
                    prior=bundle.prior,
                    clearance_m=bundle.clearance_m,
                    mesh_frac_lit=bundle.mesh_frac_lit,
                    crest_static=bundle.crest_static,
                    band58_extra=extra58,
                    band415_extra=extra4,
                    tx_sub_rc=bundle.tx_sub_rc,
                )
            )
            knife_feats = LunarSepResUNet.build_knife_features_v2(b_eff, live_415)
            lit_58 = extra58[:, 4:5] if bundle.band58_extra is not None else bundle.mesh_frac_lit
            exp_58_clean = extra58[:, 6:7] if bundle.band58_extra is not None else None
        else:
            knife_feats = LunarSepResUNet.build_knife_features(bundle, live_415)
            lit_58 = bundle.mesh_frac_lit
            exp_58_clean = None

        d58_0 = self.dec58_0(torch.cat((z58_up, a, knife_feats.to(z58_up.dtype)), dim=1))
        d58_0 = d58_0 + self.cross_gate_0(d415_0)
        if self.use_polar:
            d58_0 = self.polar_58(
                d58_0, feats[:, 2:3], feats[:, 3:4], bundle.clearance_m, tx_sub_rc=bundle.tx_sub_rc
            )

        base_prior_58 = bundle.prior[:, 1:2]
        pred_58, spec_58, _, aux_58 = self.head_58(
            d58_0,
            base_prior_58,
            bundle.clearance_m,
            lit_58,
            knife_feats,
            live_415_pred=live_415,
            exp_58_res_clean=exp_58_clean,
        )
        if void_logit_low is not None:
            aux_58["void_logit_low"] = void_logit_low

        return pred_415, spec_415, aux_415, pred_58, spec_58, aux_58

    def forward_train(
        self,
        bundle: PhysicsBundle,
        rot_k: int = 0,
        flip_h: bool = False,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
    ]:
        return self._forward_core(bundle)

    def forward_from_features(
        self,
        bundle: PhysicsBundle,
        return_aux: bool = False,
        rot_k: int = 0,
        flip_h: bool = False,
        d4_views: list[tuple[bool, int]] | None = None,
    ):
        pred_415, spec_415, aux_415, pred_58, spec_58, aux_58 = self._forward_core(bundle)
        if return_aux:
            return pred_415, spec_415, aux_415, pred_58, spec_58, aux_58
        return pred_415, pred_58

    def forward(
        self,
        bundle: PhysicsBundle,
        return_aux: bool = False,
        rot_k: int = 0,
        flip_h: bool = False,
        d4_views: list[tuple[bool, int]] | None = None,
    ):
        return self.forward_from_features(
            bundle, return_aux=return_aux, rot_k=rot_k, flip_h=flip_h, d4_views=d4_views
        )

    @torch.inference_mode()
    def predict_tta(
        self,
        bundle: PhysicsBundle,
        tta_mode: str = "4x",
        use_bf16: bool = True,
        amp_enabled: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast hoisted D4 TTA running ALL views in ONE batched GPU forward pass for BOTH bands."""
        if tta_mode == "1x":
            views = [(False, 0)]
        elif tta_mode == "2x":
            views = list(D4_SUBGROUP_2)
        elif tta_mode == "4x":
            views = list(D4_SUBGROUP_4)
        elif tta_mode == "8x":
            views = list(D4_SYMMETRIES)
        else:
            raise ValueError(f"Unknown tta_mode={tta_mode!r}; choose '1x', '2x', '4x', or '8x'")

        B = bundle.feats.shape[0]
        device = bundle.feats.device
        use_amp = (bool(amp_enabled) if amp_enabled is not None else bool(use_bf16)) and device.type in ("cuda", "xpu")

        if len(views) == 1:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                p4, p5 = self.forward_from_features(bundle)
                return p4.float(), p5.float()

        sub_bundles = [bundle.apply_d4(fh, rk) for fh, rk in views]
        cat_bundle = PhysicsBundle(
            feats=torch.cat([sb.feats for sb in sub_bundles], dim=0),
            prior=torch.cat([sb.prior for sb in sub_bundles], dim=0),
            clearance_m=torch.cat([sb.clearance_m for sb in sub_bundles], dim=0),
            mesh_frac_lit=torch.cat([sb.mesh_frac_lit for sb in sub_bundles], dim=0),
            crest_static=torch.cat([sb.crest_static for sb in sub_bundles], dim=0),
            band58_extra=(
                torch.cat([sb.band58_extra for sb in sub_bundles], dim=0)
                if bundle.band58_extra is not None
                else None
            ),
            band415_extra=(
                torch.cat([sb.band415_extra for sb in sub_bundles], dim=0)
                if bundle.band415_extra is not None
                else None
            ),
            tx_sub_rc=(
                torch.cat([sb.tx_sub_rc for sb in sub_bundles], dim=0)
                if bundle.tx_sub_rc is not None
                else None
            ),
        )

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            p4_cat, p5_cat = self.forward_from_features(cat_bundle, d4_views=views)
            p4_cat = p4_cat.float()
            p5_cat = p5_cat.float()

        acc4 = torch.zeros((B, bundle.feats.shape[-2], bundle.feats.shape[-1]), device=device, dtype=torch.float32)
        acc5 = torch.zeros_like(acc4)
        for idx, (fh, rk) in enumerate(views):
            p4_i = p4_cat[idx * B : (idx + 1) * B].unsqueeze(1)
            p5_i = p5_cat[idx * B : (idx + 1) * B].unsqueeze(1)
            acc4 = acc4 + invert_d4_spatial(p4_i, fh, rk).squeeze(1)
            acc5 = acc5 + invert_d4_spatial(p5_i, fh, rk).squeeze(1)
        denom = float(len(views))
        return acc4 / denom, acc5 / denom


# =========================================================================
# 3c. Orthogonal Pretrained Family D: ConvNeXt-Tiny Pretrained UNet
# =========================================================================


class LayerNorm2d(nn.Module):
    """Channels-first per-pixel LayerNorm matching torchvision ConvNeXt LayerNorm2d (eps=1e-6)."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_channels))
        self.bias = nn.Parameter(torch.zeros(self.num_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.num_channels,), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class _ConvNeXtTinyBlock(nn.Module):
    """Pure-PyTorch NCHW ConvNeXt block matching torchvision CNBlock weights 1-to-1."""

    def __init__(self, dim: int, layer_scale_init: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=True)
        self.norm = LayerNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, kernel_size=1, bias=True)
        self.pwconv2 = nn.Conv2d(4 * dim, dim, kernel_size=1, bias=True)
        self.layer_scale = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv2(F.gelu(self.pwconv1(h)))
        return x + self.layer_scale * h


class ConvNeXtTinyTrunk(nn.Module):
    """Pure-PyTorch ConvNeXt-Tiny trunk matching `torchvision.models.convnext_tiny().features` 1-to-1.

    Zero `torchvision` import at module load or inference time. Only `load_pretrained_imagenet1k()`
    lazily imports `torchvision` at Step 0 of training when `--pretrained` is explicitly requested.
    """

    DIMS: tuple[int, ...] = (96, 192, 384, 768)
    DEPTHS: tuple[int, ...] = (3, 3, 9, 3)

    def __init__(self, in_ch: int):
        super().__init__()
        self.in_ch = int(in_ch)
        # Physics-to-Pretrained Stem: Step 0 starts purely on pretrained RGB 4x4 filters while
        # zero-initialized stem_phys immediately receives full physics gradients.
        self.stem_adapter = nn.Conv2d(self.in_ch, 3, kernel_size=1, bias=True)
        self.stem_rgb = nn.Conv2d(3, self.DIMS[0], kernel_size=4, stride=4, padding=0, bias=True)
        self.stem_phys = nn.Conv2d(self.in_ch, self.DIMS[0], kernel_size=4, stride=4, padding=0, bias=True)
        nn.init.zeros_(self.stem_phys.weight)
        nn.init.zeros_(self.stem_phys.bias)
        self.stem_norm = LayerNorm2d(self.DIMS[0], eps=1e-6)

        self.stages = nn.ModuleList(
            [nn.Sequential(*[_ConvNeXtTinyBlock(d) for _ in range(n)]) for d, n in zip(self.DIMS, self.DEPTHS)]
        )
        self.downsamplers = nn.ModuleList(
            [
                nn.Sequential(
                    LayerNorm2d(self.DIMS[i], eps=1e-6),
                    nn.Conv2d(self.DIMS[i], self.DIMS[i + 1], kernel_size=2, stride=2, bias=True),
                )
                for i in range(len(self.DIMS) - 1)
            ]
        )

    def pretrained_parameters(self):
        """Yield exactly the 178 pretrained ConvNeXt-Tiny parameters (excluding physics adapters)."""
        for mod in (self.stem_rgb, self.stem_norm, self.stages, self.downsamplers):
            yield from mod.parameters()

    def load_pretrained_state_dict(self, tv_sd: dict[str, torch.Tensor]) -> int:
        """Strictly copy 100% of `torchvision.models.convnext_tiny().features` weights into this trunk."""
        feats_sd: dict[str, torch.Tensor] = {}
        for k, v in tv_sd.items():
            if k.startswith("classifier."):
                continue
            key = k[len("features.") :] if k.startswith("features.") else k
            feats_sd[key] = v

        mapping: list[tuple[str, nn.Parameter]] = [
            ("0.0.weight", self.stem_rgb.weight),
            ("0.0.bias", self.stem_rgb.bias),
            ("0.1.weight", self.stem_norm.weight),
            ("0.1.bias", self.stem_norm.bias),
        ]
        for s_idx, depth in enumerate(self.DEPTHS):
            tv_stage = 2 * s_idx + 1
            for b_idx in range(depth):
                blk: _ConvNeXtTinyBlock = self.stages[s_idx][b_idx]  # type: ignore[assignment]
                p = f"{tv_stage}.{b_idx}"
                mapping.extend(
                    [
                        (f"{p}.block.0.weight", blk.dwconv.weight),
                        (f"{p}.block.0.bias", blk.dwconv.bias),
                        (f"{p}.block.2.weight", blk.norm.weight),
                        (f"{p}.block.2.bias", blk.norm.bias),
                        (f"{p}.block.3.weight", blk.pwconv1.weight),
                        (f"{p}.block.3.bias", blk.pwconv1.bias),
                        (f"{p}.block.5.weight", blk.pwconv2.weight),
                        (f"{p}.block.5.bias", blk.pwconv2.bias),
                        (f"{p}.layer_scale", blk.layer_scale),
                    ]
                )
            if s_idx < len(self.downsamplers):
                tv_down = 2 * s_idx + 2
                down = self.downsamplers[s_idx]
                mapping.extend(
                    [
                        (f"{tv_down}.0.weight", down[0].weight),
                        (f"{tv_down}.0.bias", down[0].bias),
                        (f"{tv_down}.1.weight", down[1].weight),
                        (f"{tv_down}.1.bias", down[1].bias),
                    ]
                )

        expected_keys = {k for k, _ in mapping}
        actual_keys = set(feats_sd.keys())
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        if missing or unexpected:
            raise RuntimeError(
                f"ConvNeXt-Tiny state_dict key mismatch: missing={missing[:8]} (total {len(missing)}), "
                f"unexpected={unexpected[:8]} (total {len(unexpected)})"
            )

        with torch.no_grad():
            for tv_key, param in mapping:
                src = feats_sd[tv_key]
                if tv_key.endswith((".block.3.weight", ".block.5.weight")) and src.ndim == 2:
                    src = src.unsqueeze(-1).unsqueeze(-1)
                elif tv_key.endswith(".layer_scale") and src.ndim == 3:
                    src = src.unsqueeze(0)
                if tuple(src.shape) != tuple(param.shape):
                    raise RuntimeError(
                        f"Shape mismatch for ConvNeXt-Tiny key '{tv_key}': "
                        f"got {tuple(src.shape)}, expected {tuple(param.shape)}"
                    )
                param.copy_(src.to(device=param.device, dtype=param.dtype))

        return len(mapping)

    def load_pretrained_imagenet1k(self) -> int:
        """Lazily import torchvision and load IMAGENET1K_V1 ConvNeXt-Tiny weights into the trunk."""
        try:
            from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
        except ImportError as exc:
            raise RuntimeError(
                "torchvision is required only when loading ImageNet-1K pretrained weights (--pretrained). "
                "Install torchvision in the training environment or omit --pretrained."
            ) from exc
        tv_model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        return self.load_pretrained_state_dict(tv_model.features.state_dict())

    def forward(
        self,
        x: torch.Tensor,
        hr1_inject: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x0 = self.stem_norm(self.stem_rgb(self.stem_adapter(x)) + self.stem_phys(x))
        if hr1_inject is not None:
            x0 = x0 + hr1_inject
        s0 = self.stages[0](x0)
        s1 = self.stages[1](self.downsamplers[0](s0))
        s2 = self.stages[2](self.downsamplers[1](s1))
        s3 = self.stages[3](self.downsamplers[2](s2))
        return s0, s1, s2, s3


class LunarPretrainedConvNeXtUNet(nn.Module):
    """Orthogonal Pretrained Family D (`convnext_tiny_pretrained`): ConvNeXt-Tiny trunk + GroupedSEStem
    256/128 side-encoder with encoder-stage Polar(192x128) feeding the trunk + 64x64/32x32 FFT +
    32x32 SymmetricAxialAttention2D + physics heads.

    Exposes the exact `LunarSepResUNet` contract (`forward_train`, `forward_from_features`, `forward`,
    `predict_tta`) plus `trunk_parameters()` and `load_pretrained_imagenet1k()`.
    """

    def __init__(
        self,
        band: int,
        width: int = 64,
        use_polar: bool = True,
        band58_v2: bool = False,
        band415_v2: bool = False,
        band58_v3: bool = False,
    ):
        super().__init__()
        if band not in (0, 1):
            raise ValueError(f"band must be 0 (415 MHz) or 1 (5.8 GHz), got {band}")
        self.band = band
        self.width = width
        self.use_polar = bool(use_polar)
        self.band58_v3 = bool(band58_v3) if band == 1 else False
        self.band58_v2 = bool(band58_v2 or self.band58_v3) if band == 1 else False
        self.band415_v2 = bool(band415_v2) if band == 0 else False

        if band == 0:
            if self.band415_v2:
                in_ch = (LunarPhysicsExtractor.OUT_CHANNELS - 2) + 4
            else:
                in_ch = LunarPhysicsExtractor.OUT_CHANNELS
        elif self.band58_v2:
            in_ch = (LunarPhysicsExtractor.OUT_CHANNELS - 2) + 7 + 5
        else:
            in_ch = LunarPhysicsExtractor.OUT_CHANNELS + 7

        w0, w1 = width, width * 2
        g1 = 8 if w1 % 8 == 0 else 4

        # Parallel full-res 256/128 side-encoder (GroupedSEStem + encoder-stage Polar feeding trunk)
        self.hr0_stem = GroupedSEStem(in_ch, out_width=w0)
        self.hr0 = nn.Sequential(
            ResConvBlock(w0, w0, use_se=True),
            ResConvBlock(w0, w0, use_se=True),
        )
        self.hr1_down = nn.Sequential(
            nn.Conv2d(w0, w1, kernel_size=2, stride=2),
            nn.GroupNorm(g1, w1),
            nn.SiLU(),
        )
        self.hr1 = nn.Sequential(
            ResConvBlock(w1, w1, use_se=True),
            ResConvBlock(w1, w1, use_se=True),
        )
        if self.use_polar:
            self.polar_branch = RegimeGatedPolarBranch(w1, n_theta=192, n_rho=128)
        dec1_ch = self._build_trunk_and_decoder(in_ch, w1)
        self.dec_hr1 = nn.Sequential(nn.Conv2d(dec1_ch + w1, w1, kernel_size=1), ResConvBlock(w1, w1, use_se=True))
        if self.band58_v3:
            self.void_up1 = VoidGatedUpsample(w1)
        self.dec_hr0 = nn.Sequential(nn.Conv2d(w1 + w0, w0, kernel_size=1), ResConvBlock(w0, w0, use_se=True))

        if band == 0:
            self.head = FourRegimeMoEHead(w0, band415_v2=self.band415_v2)
        elif self.band58_v2:
            self.head = BifurcatedKnifeHead(w0, knife_channels=8, band58_v2=True, band58_v3=self.band58_v3)
        else:
            self.head = BifurcatedKnifeHead(w0, knife_channels=7, band58_v2=False, band58_v3=False)

    def _build_trunk_and_decoder(self, in_ch: int, w1: int) -> int:
        """Build trunk, hr1 injection, FFT/axial context and dec3..dec1; return dec1 channels."""
        self.hr1_to_s1 = nn.Conv2d(w1, 96, kernel_size=2, stride=2, bias=True)
        self.hr1_to_s1_scale = nn.Parameter(torch.full((1, 96, 1, 1), 1e-2))

        # Pure-PyTorch ConvNeXt-Tiny trunk + 64x64/32x32 FFT + D4-equivariant axial context at stride-8 (32x32, 192 ch)
        self.trunk = ConvNeXtTinyTrunk(in_ch)
        self.spec_s0 = FullSpectrumMixingBlock2D(96, modes_h=16, modes_w=16)
        self.spec_s1 = FullSpectrumMixingBlock2D(192, modes_h=12, modes_w=12)
        self.axial_s1 = SymmetricAxialAttention2D(192, num_heads=6, max_len=32)

        # U-Net decoder: 8x8 (768) -> 16x16 (384) -> 32x32 (192) -> 64x64 (96) -> 128x128 (2w) -> 256x256 (w)
        self.dec3 = nn.Sequential(nn.Conv2d(768 + 384, 384, kernel_size=1), ResConvBlock(384, 384, use_se=True))
        self.dec2 = nn.Sequential(nn.Conv2d(384 + 192, 192, kernel_size=1), ResConvBlock(192, 192, use_se=True))
        self.dec1 = nn.Sequential(nn.Conv2d(192 + 96, 96, kernel_size=1), ResConvBlock(96, 96, use_se=True))
        return 96

    def trunk_parameters(self):
        """Return pretrained trunk parameters for differential LR grouping."""
        return self.trunk.pretrained_parameters()

    def load_pretrained_state_dict(self, tv_sd: dict[str, torch.Tensor]) -> int:
        return self.trunk.load_pretrained_state_dict(tv_sd)

    def load_pretrained_imagenet1k(self) -> int:
        return self.trunk.load_pretrained_imagenet1k()

    def forward_from_features(
        self,
        bundle: PhysicsBundle,
        live_415_pred: torch.Tensor | None = None,
        return_aux: bool = False,
        rot_k: int = 0,
        flip_h: bool = False,
        d4_views: list[tuple[bool, int]] | None = None,
    ):
        feats = bundle.feats
        knife_feats = None
        if self.band == 1:
            if self.band58_v2:
                if bundle.band58_extra is None:
                    raise ValueError(
                        "LunarPretrainedConvNeXtUNet(band=1, band58_v2=True) requires bundle.band58_extra"
                    )
                knife_feats = LunarSepResUNet.build_knife_features_v2(bundle, live_415_pred)
                stem_in = torch.cat(
                    [
                        feats[:, :34],
                        feats[:, 36:],
                        bundle.band58_extra,
                        knife_feats[:, 1:2],
                        knife_feats[:, 4:8],
                    ],
                    dim=1,
                )
            else:
                knife_feats = LunarSepResUNet.build_knife_features(bundle, live_415_pred)
                stem_in = torch.cat([feats, knife_feats], dim=1)
        else:
            if self.band415_v2:
                if bundle.band415_extra is None:
                    raise ValueError(
                        "LunarPretrainedConvNeXtUNet(band=0, band415_v2=True) requires bundle.band415_extra"
                    )
                stem_in = torch.cat([feats[:, :34], feats[:, 36:], bundle.band415_extra], dim=1)
            else:
                stem_in = feats

        hr0 = self.hr0(self.hr0_stem(stem_in))
        hr1 = self.hr1(self.hr1_down(hr0))
        if self.use_polar:
            hr1 = self.polar_branch(
                hr1, feats[:, 2:3], feats[:, 3:4], bundle.clearance_m, tx_sub_rc=bundle.tx_sub_rc
            )

        hr1_inject = self.hr1_to_s1_scale * self.hr1_to_s1(hr1)
        s0, s1, s2, s3 = self.trunk(stem_in, hr1_inject=hr1_inject)
        s0 = self.spec_s0(s0, rot_k=rot_k, flip_h=flip_h, d4_views=d4_views)
        s1 = self.axial_s1(self.spec_s1(s1, rot_k=rot_k, flip_h=flip_h, d4_views=d4_views))

        z = self.dec3(torch.cat((F.interpolate(s3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2), dim=1))
        z = self.dec2(torch.cat((F.interpolate(z, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1), dim=1))
        z = self.dec1(torch.cat((F.interpolate(z, size=s0.shape[-2:], mode="bilinear", align_corners=False), s0), dim=1))
        z = self.dec_hr1(torch.cat((F.interpolate(z, size=hr1.shape[-2:], mode="bilinear", align_corners=False), hr1), dim=1))

        void_logit_low = None
        if self.band58_v3:
            z_up, void_logit_low = self.void_up1(z, size=hr0.shape[-2:])
            z = self.dec_hr0(torch.cat((z_up, hr0), dim=1))
        else:
            z = self.dec_hr0(torch.cat((F.interpolate(z, size=hr0.shape[-2:], mode="bilinear", align_corners=False), hr0), dim=1))

        base_prior = bundle.prior[:, self.band : self.band + 1]
        if self.band == 0:
            if self.band415_v2:
                extra4 = bundle.band415_extra
                assert extra4 is not None
                pred, spec_preds, weights = self.head(
                    z,
                    base_prior,
                    bundle.clearance_m,
                    extra4[:, 2:3],
                    band=0,
                    exp_415_res=feats[:, -3:-2],
                )
            else:
                pred, spec_preds, weights = self.head(
                    z, base_prior, bundle.clearance_m, bundle.mesh_frac_lit, band=0
                )
            if return_aux:
                return pred, spec_preds, weights, {}
            return pred

        if self.band58_v2:
            extra = bundle.band58_extra
            assert extra is not None
            pred, spec_preds, weights, aux = self.head(
                z,
                base_prior,
                bundle.clearance_m,
                extra[:, 4:5],
                knife_feats,
                live_415_pred=live_415_pred,
                exp_58_res_clean=extra[:, 6:7],
            )
            if void_logit_low is not None:
                aux["void_logit_low"] = void_logit_low
        else:
            pred, spec_preds, weights, aux = self.head(
                z, base_prior, bundle.clearance_m, bundle.mesh_frac_lit, knife_feats, live_415_pred=live_415_pred
            )
        if return_aux:
            return pred, spec_preds, weights, aux
        return pred

    def forward_train(
        self,
        bundle: PhysicsBundle,
        live_415_pred: torch.Tensor | None = None,
        rot_k: int = 0,
        flip_h: bool = False,
    ):
        return self.forward_from_features(
            bundle, live_415_pred=live_415_pred, return_aux=True, rot_k=rot_k, flip_h=flip_h
        )

    def forward(
        self,
        bundle: PhysicsBundle,
        live_415_pred: torch.Tensor | None = None,
        return_aux: bool = False,
        rot_k: int = 0,
        flip_h: bool = False,
        d4_views: list[tuple[bool, int]] | None = None,
    ):
        return self.forward_from_features(
            bundle,
            live_415_pred=live_415_pred,
            return_aux=return_aux,
            rot_k=rot_k,
            flip_h=flip_h,
            d4_views=d4_views,
        )

    @torch.inference_mode()
    def predict_tta(
        self,
        bundle: PhysicsBundle,
        tta_mode: str = "4x",
        live_415_pred: torch.Tensor | None = None,
        use_bf16: bool = True,
        return_gates: bool = False,
    ):
        return LunarSepResUNet.predict_tta(
            self,
            bundle,
            tta_mode=tta_mode,
            live_415_pred=live_415_pred,
            use_bf16=use_bf16,
            return_gates=return_gates,
        )


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with frozen ImageNet running stats and a trainable affine.

    At batch_size=2 batch statistics are noise, and train/eval BN divergence would make the EMA
    and TTA paths see a different network than training did, so the stats never update.
    """

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.num_features))
        self.bias = nn.Parameter(torch.zeros(self.num_features))
        self.register_buffer("running_mean", torch.zeros(self.num_features))
        self.register_buffer("running_var", torch.ones(self.num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * torch.rsqrt(self.running_var + self.eps)
        shift = self.bias - self.running_mean * scale
        return x * scale.view(1, -1, 1, 1).to(x.dtype) + shift.view(1, -1, 1, 1).to(x.dtype)


class _ResNetBottleneck(nn.Module):
    """torchvision ResNet-50 v1.5 Bottleneck (stride on the 3x3 conv) with matching module names."""

    expansion = 4

    def __init__(self, cin: int, planes: int, stride: int = 1):
        super().__init__()
        cout = planes * self.expansion
        self.conv1 = nn.Conv2d(cin, planes, kernel_size=1, bias=False)
        self.bn1 = FrozenBatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = FrozenBatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, cout, kernel_size=1, bias=False)
        self.bn3 = FrozenBatchNorm2d(cout)
        self.downsample: nn.Module | None = None
        if stride != 1 or cin != cout:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=1, stride=stride, bias=False),
                FrozenBatchNorm2d(cout),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = self.bn3(self.conv3(h))
        identity = x if self.downsample is None else self.downsample(x)
        return F.relu(h + identity)


class ResNet50Trunk(nn.Module):
    """Pure-PyTorch ResNet-50 trunk whose state_dict keys equal torchvision `resnet50()` minus `fc.*`.

    Zero `torchvision` import at module load or inference time; only `load_pretrained_imagenet1k()`
    imports it lazily when `--pretrained` is requested.
    """

    DIMS: tuple[int, ...] = (256, 512, 1024, 2048)
    DEPTHS: tuple[int, ...] = (3, 4, 6, 3)
    STEM_DIM: int = 64
    _ADAPTER_PREFIXES: tuple[str, ...] = ("stem_adapter.", "stem_phys.")

    def __init__(self, in_ch: int):
        super().__init__()
        self.in_ch = int(in_ch)
        # Same physics-to-pretrained stem as ConvNeXtTinyTrunk: Step 0 runs on pretrained RGB filters
        # while the zero-initialized stem_phys path receives full physics gradients.
        self.stem_adapter = nn.Conv2d(self.in_ch, 3, kernel_size=1, bias=True)
        self.conv1 = nn.Conv2d(3, self.STEM_DIM, kernel_size=7, stride=2, padding=3, bias=False)
        self.stem_phys = nn.Conv2d(self.in_ch, self.STEM_DIM, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.zeros_(self.stem_phys.weight)
        self.bn1 = FrozenBatchNorm2d(self.STEM_DIM)

        cin = self.STEM_DIM
        for i, depth in enumerate(self.DEPTHS):
            planes = self.DIMS[i] // _ResNetBottleneck.expansion
            stride = 1 if i == 0 else 2
            blocks = [_ResNetBottleneck(cin, planes, stride=stride)]
            blocks += [_ResNetBottleneck(self.DIMS[i], planes) for _ in range(depth - 1)]
            setattr(self, f"layer{i + 1}", nn.Sequential(*blocks))
            cin = self.DIMS[i]

    def pretrained_parameters(self):
        """Yield exactly the 159 pretrained ResNet-50 parameters (excluding physics adapters)."""
        for mod in (self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from mod.parameters()

    def load_pretrained_state_dict(self, tv_sd: dict[str, torch.Tensor]) -> int:
        """Strictly copy every torchvision `resnet50()` conv/BN tensor (params + running stats) into the trunk."""
        src: dict[str, torch.Tensor] = {}
        for k, v in tv_sd.items():
            if k.startswith("fc.") or k.endswith("num_batches_tracked"):
                continue
            src[k] = v
        own = {k: t for k, t in self.state_dict().items() if not k.startswith(self._ADAPTER_PREFIXES)}

        missing = sorted(set(own) - set(src))
        unexpected = sorted(set(src) - set(own))
        if missing or unexpected:
            raise RuntimeError(
                f"ResNet-50 state_dict key mismatch: missing={missing[:8]} (total {len(missing)}), "
                f"unexpected={unexpected[:8]} (total {len(unexpected)})"
            )
        with torch.no_grad():
            for k, dst in own.items():
                if tuple(src[k].shape) != tuple(dst.shape):
                    raise RuntimeError(
                        f"Shape mismatch for ResNet-50 key '{k}': got {tuple(src[k].shape)}, expected {tuple(dst.shape)}"
                    )
                dst.copy_(src[k].to(device=dst.device, dtype=dst.dtype))
        return len(own)

    def load_pretrained_imagenet1k(self) -> int:
        """Lazily import torchvision and load IMAGENET1K_V2 ResNet-50 weights into the trunk."""
        try:
            from torchvision.models import ResNet50_Weights, resnet50
        except ImportError as exc:
            raise RuntimeError(
                "torchvision is required only when loading ImageNet-1K pretrained weights (--pretrained). "
                "Install torchvision in the training environment or omit --pretrained."
            ) from exc
        tv_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        return self.load_pretrained_state_dict(tv_model.state_dict())

    def forward(
        self,
        x: torch.Tensor,
        hr1_inject: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x0 = F.relu(self.bn1(self.conv1(self.stem_adapter(x)) + self.stem_phys(x)))
        if hr1_inject is not None:
            x0 = x0 + hr1_inject
        x0 = F.max_pool2d(x0, kernel_size=3, stride=2, padding=1)
        s0 = self.layer1(x0)
        s1 = self.layer2(s0)
        s2 = self.layer3(s1)
        s3 = self.layer4(s2)
        return s0, s1, s2, s3


class LunarPretrainedResNet50UNet(LunarPretrainedConvNeXtUNet):
    """Orthogonal Pretrained Family E (`resnet50_pretrained`): frozen-BN ResNet-50 trunk inside the same
    GroupedSEStem + encoder-stage Polar + 64x64/32x32 FFT + 32x32 axial + physics-head recipe as Family D.

    The post-Polar hr1 (128x128) is injected after the trunk's stride-2 stem, also at 128x128, so the
    1x1 injection conv introduces no spatial shift.
    """

    def _build_trunk_and_decoder(self, in_ch: int, w1: int) -> int:
        stem = ResNet50Trunk.STEM_DIM
        d0, d1, d2, d3 = ResNet50Trunk.DIMS
        self.hr1_to_s1 = nn.Conv2d(w1, stem, kernel_size=1, bias=True)
        self.hr1_to_s1_scale = nn.Parameter(torch.full((1, stem, 1, 1), 1e-2))

        self.trunk = ResNet50Trunk(in_ch)
        self.spec_s0 = FullSpectrumMixingBlock2D(d0, modes_h=16, modes_w=16)
        self.spec_s1 = FullSpectrumMixingBlock2D(d1, modes_h=12, modes_w=12)
        self.axial_s1 = SymmetricAxialAttention2D(d1, num_heads=8, max_len=32)

        # U-Net decoder: 8x8 (2048) -> 16x16 (384) -> 32x32 (256) -> 64x64 (128) -> 128x128 (2w) -> 256x256 (w)
        self.dec3 = nn.Sequential(nn.Conv2d(d3 + d2, 384, kernel_size=1), ResConvBlock(384, 384, use_se=True))
        self.dec2 = nn.Sequential(nn.Conv2d(384 + d1, 256, kernel_size=1), ResConvBlock(256, 256, use_se=True))
        self.dec1 = nn.Sequential(nn.Conv2d(256 + d0, 128, kernel_size=1), ResConvBlock(128, 128, use_se=True))
        return 128


def build_lunar_model(
    band: int = -1,
    arch: str = "sep_resunet",
    use_axial: bool = False,
    **kwargs,
) -> nn.Module:
    """Instantiate a clean lunar-gc1 architecture family (one of `MODEL_ARCHS`)."""
    if arch == "sep_resunet":
        return LunarSepResUNet(band=band, use_axial=use_axial, **kwargs)
    if arch == "convnext_axial":
        return LunarConvNeXtAxialUNet(band=band, **kwargs)
    if arch == "joint_dualdec":
        return LunarJointDualDecUNet(band=band, **kwargs)
    if arch == "convnext_tiny_pretrained":
        return LunarPretrainedConvNeXtUNet(band=band, **kwargs)
    if arch == "resnet50_pretrained":
        return LunarPretrainedResNet50UNet(band=band, **kwargs)
    raise ValueError(f"Unknown arch={arch!r}; expected one of {MODEL_ARCHS}")


# =========================================================================
# 4. Pure-MSE Cosine-Annealed Loss (Audit P0-04 Fixed: Zero Non-Zero Floors!)
# =========================================================================

def compute_void_proximity_target(mask: torch.Tensor) -> torch.Tensor:
    """GPU-native, D4-equivariant multi-ring proximity target in [0, 1] over `~mask` (radii 1..4 px).

    Exact 0.0 for valid pixels > 4 px from any void; decays smoothly 1.00 (dist=1) -> 0.25 (dist=4).
    """
    squeeze = mask.ndim == 3
    void = (~mask.bool()).float()
    if squeeze:
        void = void.unsqueeze(1)
    d1 = F.max_pool2d(void, kernel_size=3, stride=1, padding=1)
    d2 = F.max_pool2d(d1, kernel_size=3, stride=1, padding=1)
    d3 = F.max_pool2d(d2, kernel_size=3, stride=1, padding=1)
    d4 = F.max_pool2d(d3, kernel_size=3, stride=1, padding=1)
    prox = 0.25 * (d1 + d2 + d3 + d4)
    return prox.squeeze(1) if squeeze else prox


def valid_pair_gradient_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 spatial gradient loss strictly over pairs of adjacent valid pixels."""
    v = mask.bool()
    vy = v[:, 1:, :] & v[:, :-1, :]
    vx = v[:, :, 1:] & v[:, :, :-1]
    dy_p = pred[:, 1:, :] - pred[:, :-1, :]
    dy_t = target[:, 1:, :] - target[:, :-1, :]
    dx_p = pred[:, :, 1:] - pred[:, :, :-1]
    dx_t = target[:, :, 1:] - target[:, :, :-1]
    ly = torch.where(vy, (dy_p - dy_t).abs(), 0.0).sum() / vy.sum().clamp_min(1)
    lx = torch.where(vx, (dx_p - dx_t).abs(), 0.0).sum() / vx.sum().clamp_min(1)
    return 0.5 * (ly + lx)


def cosine_anneal_alpha(step: int, target_steps: int, anneal_start_frac: float = 0.80) -> float:
    """Returns 1.0 for first `anneal_start_frac` of steps, then cosine-anneals cleanly to EXACT 0.0."""
    cutoff = anneal_start_frac * float(target_steps)
    if float(step) <= cutoff:
        return 1.0
    prog = min(1.0, (float(step) - cutoff) / max(1.0, float(target_steps) - cutoff))
    return 0.5 * (1.0 + math.cos(math.pi * prog))


def metric_aligned_loss(
    pred: torch.Tensor,
    spec_preds: torch.Tensor,
    aux: dict[str, torch.Tensor],
    y: torch.Tensor,
    mask: torch.Tensor,
    clearance_m: torch.Tensor,
    band: int,
    step: int,
    target_steps: int,
    y_415: torch.Tensor | None = None,
    mask_415: torch.Tensor | None = None,
    grad_weight: float = 0.12,
    anneal_start_frac: float = 0.80,
    anneal_frac: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Metric-aligned training loss that converges to EXACT unweighted pooled masked MSE / 400.

    At `step >= target_steps`, `alpha == 0.0`, so every auxiliary/regime/Huber/gradient term
    has exact weight 0.0 and `total_loss == raw_mse / 400.0`.
    """
    v = mask.bool()
    c = clearance_m.squeeze(1).float() if clearance_m.ndim == 4 else clearance_m.float()
    pf = pred.float()
    yf = y.float()

    diff = torch.where(v, pf - yf, torch.zeros_like(pf))
    raw_mse = diff.square().sum() / v.sum().clamp_min(1)

    eff_start_frac = (
        max(0.0, min(1.0, 1.0 - float(anneal_frac)))
        if anneal_frac is not None
        else float(anneal_start_frac)
    )
    alpha = cosine_anneal_alpha(step, target_steps, anneal_start_frac=eff_start_frac)
    if alpha <= 0.0:
        return raw_mse / 400.0, raw_mse

    if band == 1:
        w_base = torch.ones_like(c)
        w_base = torch.where((c >= 0.25) & (c < 1.00), 1.40, w_base)
        w_base = torch.where((c >= 0.00) & (c < 0.25), 2.00, w_base)
        w_base = torch.where((c >= -0.35) & (c < 0.00), 1.50, w_base)
        w_base = torch.where(c < -0.35, 1.15, w_base)
    else:
        w_base = torch.ones_like(c)
        w_base = torch.where((c >= 0.25) & (c < 1.00), 1.25, w_base)
        w_base = torch.where((c >= 0.00) & (c < 0.25), 1.60, w_base)
        w_base = torch.where(c < 0.00, 1.25, w_base)

    w_eff = 1.0 + alpha * (w_base - 1.0)
    weighted_mse = (w_eff * diff.square() * v.float()).sum() / (w_eff * v.float()).sum().clamp_min(1.0)

    # Clear-LOS Huber + spatial gradient + 4-regime specialist aux (ALL annealed cleanly by alpha -> 0!)
    los_mask = v & (c >= 1.0)
    los_huber = F.smooth_l1_loss(pf / 20.0, yf / 20.0, reduction="none", beta=0.05)
    los_loss = torch.where(los_mask, los_huber, 0.0).sum() / los_mask.sum().clamp_min(1)
    grad_loss = valid_pair_gradient_loss(pf / 20.0, yf / 20.0, v)

    m0 = v & (c >= 0.80)
    m1 = v & (c >= 0.20) & (c < 1.10)
    m2 = v & (c >= -0.10) & (c < 0.35)
    m3 = v & (c < 0.05)
    aux_total = torch.tensor(0.0, device=pf.device, dtype=torch.float32)
    for k, mk in enumerate((m0, m1, m2, m3)):
        err_k = torch.where(mk, ((spec_preds[:, k].float() - yf) / 20.0).square(), 0.0).sum() / mk.sum().clamp_min(1)
        aux_total = aux_total + 0.25 * err_k

    total_loss = (weighted_mse / 400.0) + alpha * (0.15 * los_loss + grad_weight * grad_loss + 0.10 * aux_total)

    # H33 5.8 GHz grazing lit/occluded auxiliary supervision (annealed cleanly to 0!)
    if band == 1 and y_415 is not None and "occ_logit" in aux:
        cross_excess_gt = (yf - y_415.float()) - FSPL_DELTA_58_MINUS_415_DB
        t_occ = ((cross_excess_gt - 3.0) / 12.0).clamp(0.0, 1.0)
        m_graz = v & (c >= -0.35) & (c < 1.25)
        if mask_415 is not None:
            m_graz = m_graz & mask_415.bool()
        if m_graz.any():
            bce = F.binary_cross_entropy_with_logits(aux["occ_logit"].float(), t_occ, reduction="none")
            loss_gate = (bce * m_graz.float()).sum() / m_graz.sum().clamp_min(1)
            m_lit = m_graz & (t_occ < 0.20)
            m_occ = m_graz & (t_occ > 0.50)
            p_lit = aux["pred_lit"].float()
            p_occ = aux["pred_occ"].float()
            loss_lit = torch.where(m_lit, ((p_lit - yf) / 20.0).square(), 0.0).sum() / m_lit.sum().clamp_min(1)
            loss_occ = torch.where(m_occ, ((p_occ - yf) / 20.0).square(), 0.0).sum() / m_occ.sum().clamp_min(1)
            p_h33 = (1.0 - aux["prob_occ"].float()) * p_lit + aux["prob_occ"].float() * p_occ
            loss_h33 = torch.where(m_graz, ((p_h33 - yf) / 20.0).square(), 0.0).sum() / m_graz.sum().clamp_min(1)
            total_loss = total_loss + alpha * (0.12 * loss_gate + 0.15 * loss_lit + 0.18 * loss_occ + 0.15 * loss_h33)

    # Band58-v3 zero-leak auxiliary void & void-proximity supervision (annealed cleanly to 0!)
    if band == 1 and "void_logit" in aux:
        void_gt = (~v).float()
        loss_void = F.binary_cross_entropy_with_logits(aux["void_logit"].float(), void_gt)
        void_aux = 0.08 * loss_void
        if "void_prox_logit" in aux:
            void_prox_gt = compute_void_proximity_target(v)
            bce_prox = F.binary_cross_entropy_with_logits(
                aux["void_prox_logit"].float(), void_prox_gt, reduction="none"
            )
            loss_void_prox = (bce_prox * v.float()).sum() / v.sum().clamp_min(1)
            void_aux = void_aux + 0.10 * loss_void_prox
        if "void_logit_low" in aux:
            v_low_logit = aux["void_logit_low"].float()
            h_low, w_low = v_low_logit.shape[-2], v_low_logit.shape[-1]
            if void_gt.shape[-2] == h_low * 2 and void_gt.shape[-1] == w_low * 2:
                void_gt_low = F.avg_pool2d(void_gt.unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
            else:
                void_gt_low = F.adaptive_avg_pool2d(void_gt.unsqueeze(1), (h_low, w_low)).squeeze(1)
            loss_void_low = F.binary_cross_entropy_with_logits(v_low_logit, void_gt_low)
            void_aux = void_aux + 0.05 * loss_void_low
        total_loss = total_loss + alpha * void_aux

    return total_loss, raw_mse
