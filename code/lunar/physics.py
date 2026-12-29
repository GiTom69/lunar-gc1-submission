"""Clean, self-contained GPU ray tracer and simulator-exact physics features for lunar-gc1.

Zero dependency on `external/` or legacy `tools/` scripts. All features run in FP32 on GPU,
preserve exact D4 dihedral equivariance, and are computed ONCE per map before D4 TTA so
inference fits comfortably under the 500 ms/map challenge budget.

Physics fixes incorporated from the 2026-11-26 Grand Audit:
  - GPU uniform 128-step ray march (`align_corners=True`) computes clearance, crossings,
    full-res 256x256 crest position `t_at_min`, 5.8 GHz Fresnel horizon margin, and exact
    crossing-angle ITU-R P.2040 10 m lossy regolith slab loss in one pass (drops `buried_m`).
  - Subpixel grazing geometry uses true C^1 `hermite_smoothstep` over 4 D4-symmetric
    half-pixel sub-offsets + 8 dual-triangle centroids (matching Sionna's mesh area/griddata).
  - High-res 96x96 16-azimuth x 16-step bistatic + 2-bounce crater radiosity fixes the
    `align_corners` pixel-center grid bug, removes the `r_scale` 99 m saturation cap, and
    fixes the `g_par` sign bug (`+(gy*ur + gx*uc)`) so TX-facing walls illuminate shadows.
  - 3D specular module evaluates the ground bounce point (`t_spec = 0.75` for h_tx=3m, h_rx=1m)
    and removes the `/ WAVELENGTH_58_M` dimensional unit bug on `subfacet_tilt_58`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from lunar.geometry import FREQ_HZ

C_LIGHT = 299_792_458.0
WAVELENGTH_415_M = C_LIGHT / FREQ_HZ["415"]  # 0.72239 m
WAVELENGTH_58_M = C_LIGHT / FREQ_HZ["58"]    # 0.05191 m
FSPL_DELTA_58_MINUS_415_DB = 20.0 * math.log10(FREQ_HZ["58"] / FREQ_HZ["415"])  # 22.8690 dB

# NASA/TM-2024-003513 lunar regolith slab constants (Sionna RT 1.1.0 scene)
REGOLITH_EPS_R = 3.411
REGOLITH_TAN_DELTA_415 = 0.00452
REGOLITH_TAN_DELTA_58 = 0.00851
REGOLITH_SLAB_THICKNESS_M = 10.0
REGOLITH_SCATTER_S = 0.632
REGOLITH_SPECULAR_FRAC = 1.0 - REGOLITH_SCATTER_S ** 2  # 0.600576

# Internal slab attenuation at normal incidence: alpha_db_per_m = 8.68589 * (pi / lam) * sqrt(eps_r) * tan_delta
_SLAB_ALPHA_415_DB_M = 8.6858896 * (math.pi / WAVELENGTH_415_M) * math.sqrt(REGOLITH_EPS_R) * REGOLITH_TAN_DELTA_415
_SLAB_NORMAL_415_DB = _SLAB_ALPHA_415_DB_M * REGOLITH_SLAB_THICKNESS_M  # ~3.153 dB

D4_SYMMETRIES: tuple[tuple[bool, int], ...] = (
    (False, 0),
    (True, 0),
    (False, 2),
    (True, 2),
    (False, 1),
    (False, 3),
    (True, 1),
    (True, 3),
)

# 2-view subgroup (identity, 180 rot) for <500 ms 4-member TTA
D4_SUBGROUP_2: tuple[tuple[bool, int], ...] = (
    (False, 0),
    (False, 2),
)

# 4-view subgroup (identity, h-flip, 180 rot, v-flip) for fast <500 ms TTA on L4/T4
D4_SUBGROUP_4: tuple[tuple[bool, int], ...] = (
    (False, 0),
    (True, 0),
    (False, 2),
    (True, 2),
)


# =========================================================================
# 1. C^1 Smoothstep & Exact D4 Equivariance Transforms
# =========================================================================

def hermite_smoothstep(x: torch.Tensor, edge0: float, edge1: float) -> torch.Tensor:
    """C^1 cubic Hermite smoothstep S(u) = u^2 (3 - 2u) over [edge0, edge1]."""
    span = max(1e-6, float(edge1 - edge0))
    u = ((x - float(edge0)) / span).clamp(0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def apply_d4_spatial(t: torch.Tensor, flip_h: bool, rot_k: int) -> torch.Tensor:
    out = t
    if flip_h:
        out = torch.flip(out, dims=[-1])
    if rot_k:
        out = torch.rot90(out, k=rot_k, dims=[-2, -1])
    return out


def invert_d4_spatial(t: torch.Tensor, flip_h: bool, rot_k: int) -> torch.Tensor:
    out = t
    if rot_k:
        out = torch.rot90(out, k=(4 - rot_k) % 4, dims=[-2, -1])
    if flip_h:
        out = torch.flip(out, dims=[-1])
    return out


def rotate_vector_channels(
    u: torch.Tensor, v: torch.Tensor, flip_h: bool, rot_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate 2D row/col vector components (dr, dc) matching apply_d4_spatial."""
    if flip_h:
        v = -v
    if rot_k == 1:
        u, v = -v, u
    elif rot_k == 2:
        u, v = -u, -v
    elif rot_k == 3:
        u, v = v, -u
    return u, v


def apply_d4_features(
    feats: torch.Tensor,
    flip_h: bool,
    rot_k: int,
    dr_idx: int = 2,
    dc_idx: int = 3,
) -> torch.Tensor:
    """Apply D4 transform to precomputed static physics tensor (only dr, dc rotate as vectors)."""
    if not flip_h and rot_k == 0:
        return feats
    out = apply_d4_spatial(feats, flip_h, rot_k).clone()
    u, v = rotate_vector_channels(out[:, dr_idx].clone(), out[:, dc_idx].clone(), flip_h, rot_k)
    out[:, dr_idx] = u
    out[:, dc_idx] = v
    return out


def transform_tx_sub_d4(
    tx_sub_rc: torch.Tensor,
    H: int,
    W: int,
    flip_h: bool,
    rot_k: int,
) -> torch.Tensor:
    """Transform continuous TX (row, col) coords in [0, H-1] x [0, W-1] around grid center ((H-1)/2, (W-1)/2)."""
    if not flip_h and rot_k == 0:
        return tx_sub_rc
    r = tx_sub_rc[:, 0].float()
    c = tx_sub_rc[:, 1].float()
    hm1 = float(H - 1)
    wm1 = float(W - 1)
    if flip_h:
        c = wm1 - c
    if rot_k == 1:
        r, c = wm1 - c, r
    elif rot_k == 2:
        r, c = hm1 - r, wm1 - c
    elif rot_k == 3:
        r, c = c, hm1 - r
    return torch.stack((r, c), dim=1)


def _gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (coords / sigma).square())
    return k / k.sum()


def gaussian_blur_reflect(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k1d = _gaussian_kernel_1d(sigma, x.device, x.dtype)
    r = (len(k1d) - 1) // 2
    y = F.pad(x, (r, r, r, r), mode="reflect")
    y = F.conv2d(y, k1d.view(1, 1, 1, -1))
    return F.conv2d(y, k1d.view(1, 1, -1, 1))


def central_gradients(z_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """D4-equivariant central-difference terrain slopes (gy, gx) in m/px."""
    z_pad = F.pad(z_m, (1, 1, 1, 1), mode="replicate")
    gy = 0.5 * (z_pad[:, :, 2:, 1:-1] - z_pad[:, :, :-2, 1:-1])
    gx = 0.5 * (z_pad[:, :, 1:-1, 2:] - z_pad[:, :, 1:-1, :-2])
    return gy, gx


def _fresnel_rv_sq(sin_psi: torch.Tensor, eps_r: float = REGOLITH_EPS_R) -> torch.Tensor:
    """Vertical-polarization Fresnel power reflectance |R_v(psi)|^2 for grazing angle psi."""
    sp = sin_psi.clamp(0.01, 1.0)
    cos_sq = (1.0 - sp * sp).clamp_min(0.0)
    sq = torch.sqrt((eps_r - cos_sq).clamp_min(1e-4))
    rv = (eps_r * sp - sq) / (eps_r * sp + sq).clamp_min(1e-4)
    return (rv * rv).clamp(0.0, 0.999)


def _itu_slab_crossing_loss_415_db(cos_inc: torch.Tensor) -> torch.Tensor:
    """Analytical ITU-R P.2040 10 m lossy lunar regolith slab loss per obstacle crossing at 415 MHz.

    cos_inc = |k_hat . n_hat| is the incidence cosine at the actual obstacle crossing surface.
    Combines two dielectric interface transmissions (enter + exit) plus oblique internal attenuation.
    """
    ci = cos_inc.clamp(0.05, 1.0)
    sin_i_sq = (1.0 - ci * ci).clamp_min(0.0)
    cos_t = torch.sqrt((1.0 - sin_i_sq / REGOLITH_EPS_R).clamp_min(0.05))
    rv_sq = _fresnel_rv_sq(ci, REGOLITH_EPS_R)
    # Two interface transmissions + oblique slab path attenuation (10m / cos_t)
    t_interfaces_db = -20.0 * torch.log10((1.0 - rv_sq).clamp_min(0.02))
    internal_db = _SLAB_NORMAL_415_DB / cos_t
    return (t_interfaces_db + internal_db).clamp(3.2, 22.0)


# =========================================================================
# 2. Unified GPU Ray Tracer (128-Step + ITU Slab + Crest + Subpixel Mesh)
# =========================================================================

@dataclass
class PhysicsBundle:
    """Static per-map physics features computed ONCE before TTA."""
    feats: torch.Tensor         # (B, 46, H, W) static D4-equivariant physics tensor
    prior: torch.Tensor         # (B, 2, H, W) analytical 3D FSPL prior [415, 58] in dB
    clearance_m: torch.Tensor   # (B, 1, H, W) raw FP32 clearance in metres
    mesh_frac_lit: torch.Tensor # (B, 1, H, W) C^1 Hermite subpixel lit fraction in [0, 1]
    crest_static: torch.Tensor  # (B, 5, H, W) [t_at_min, mid_ridge, horizon_58, c_min3, c_drop3]
    band58_extra: torch.Tensor | None = None   # (B, 7, H, W) clean 5.8 GHz sidecar channels
    band415_extra: torch.Tensor | None = None  # (B, 4, H, W) clean 415 MHz sidecar channels
    tx_sub_rc: torch.Tensor | None = None      # (B, 2) float32 continuous subpixel TX coords (subpixel_align=True)

    def apply_d4(self, flip_h: bool, rot_k: int) -> "PhysicsBundle":
        if not flip_h and rot_k == 0:
            return self
        H, W = self.feats.shape[-2], self.feats.shape[-1]
        return PhysicsBundle(
            feats=apply_d4_features(self.feats, flip_h, rot_k, dr_idx=2, dc_idx=3),
            prior=apply_d4_spatial(self.prior, flip_h, rot_k),
            clearance_m=apply_d4_spatial(self.clearance_m, flip_h, rot_k),
            mesh_frac_lit=apply_d4_spatial(self.mesh_frac_lit, flip_h, rot_k),
            crest_static=apply_d4_spatial(self.crest_static, flip_h, rot_k),
            band58_extra=(
                apply_d4_spatial(self.band58_extra, flip_h, rot_k)
                if self.band58_extra is not None
                else None
            ),
            band415_extra=(
                apply_d4_spatial(self.band415_extra, flip_h, rot_k)
                if self.band415_extra is not None
                else None
            ),
            tx_sub_rc=(
                transform_tx_sub_d4(self.tx_sub_rc, H, W, flip_h, rot_k)
                if self.tx_sub_rc is not None
                else None
            ),
        )

    def slice_batch(self, idx: slice | list[int] | torch.Tensor) -> "PhysicsBundle":
        """Slice batch dimension (preserving rank) for per-fold OOF routing."""
        return PhysicsBundle(
            feats=self.feats[idx],
            prior=self.prior[idx],
            clearance_m=self.clearance_m[idx],
            mesh_frac_lit=self.mesh_frac_lit[idx],
            crest_static=self.crest_static[idx],
            band58_extra=self.band58_extra[idx] if self.band58_extra is not None else None,
            band415_extra=self.band415_extra[idx] if self.band415_extra is not None else None,
            tx_sub_rc=self.tx_sub_rc[idx] if self.tx_sub_rc is not None else None,
        )


def exact_tx_height(hm: torch.Tensor, tx_rc: torch.Tensor) -> torch.Tensor:
    """Simulator TX height above hm[tx], (B, 1, 1, 1).

    The organizers' TX z is floor(terrain one row below the TX pixel + 3 m), not hm[tx] + 3 (their
    2026-12-07 correction; the rule reproduces tx_z_m on all 28,050 train+val rows, E007).
    """
    B, _, H, _ = hm.shape
    b = torch.arange(B, device=hm.device)
    r = tx_rc[:, 0].long()
    c = tx_rc[:, 1].long()
    z_tx = torch.floor(hm[b, 0, (r + 1).clamp_max(H - 1), c].float() + 3.0)
    return (z_tx - hm[b, 0, r, c].float()).view(B, 1, 1, 1)


@torch.no_grad()
def trace_rays_gpu(
    hm: torch.Tensor,
    tx_rc: torch.Tensor,
    n_samples: int = 128,
    subpixel_steps: int = 48,
    tx_h: float | torch.Tensor = 3.0,
    rx_h: float = 1.0,
    chunk_size: int = 32,
    subpixel_align: bool = False,
    tx_sub_rc: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized FP32 GPU ray-tracer computing all geometry, crest, ITU slab, and subpixel mesh stats.

    Args:
        hm: (B, 1, H, W) heightmap in metres (float32).
        tx_rc: (B, 2) transmitter (row, col) pixel indices.
        n_samples: uniform ray steps for primary clearance/crossings/crest/ITU (default 128).
        subpixel_steps: ray steps for 4 D4-symmetric subpixel corner rays (default 48; 0 disables).
        subpixel_align: apply verified (+0.5, -0.5) TX-to-grid subpixel alignment (default False).
        tx_sub_rc: optional (B, 2) float32 continuous TX coordinates overriding the (+0.5, -0.5) offset.
        tx_h: TX height above hm[tx]: a float, or a (B, 1, 1, 1) tensor per sample (exact_tx_height).
    """
    B, _, H, W = hm.shape
    device = hm.device
    z_m = hm.float()
    gy, gx = central_gradients(z_m)
    norm_denom = torch.sqrt(1.0 + gx.square() + gy.square())

    rows = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1).expand(B, 1, H, W)
    cols = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W).expand(B, 1, H, W)
    if tx_sub_rc is not None:
        tr = tx_sub_rc[:, 0].float().view(B, 1, 1, 1)
        tc = tx_sub_rc[:, 1].float().view(B, 1, 1, 1)
    elif subpixel_align:
        tr = tx_rc[:, 0].float().view(B, 1, 1, 1) + 0.5
        tc = tx_rc[:, 1].float().view(B, 1, 1, 1) - 0.5
    else:
        tr = tx_rc[:, 0].float().view(B, 1, 1, 1)
        tc = tx_rc[:, 1].float().view(B, 1, 1, 1)

    dr = rows - tr  # (B, 1, H, W)
    dc = cols - tc
    d_horiz = torch.hypot(dr, dc).clamp_min(1.0)

    b_idx = torch.arange(B, device=device)
    z_tx = z_m[b_idx, 0, tx_rc[:, 0].long(), tx_rc[:, 1].long()].view(B, 1, 1, 1)
    z0 = z_tx + tx_h
    z1 = z_m + rx_h
    dz = z1 - z0
    d_3d = torch.hypot(d_horiz, dz).clamp_min(1.0)

    # Unit 3D ray vector k_hat = (dx, dy, dz) / d_3d
    kx = dc / d_3d
    ky = dr / d_3d
    kz = dz / d_3d

    # Pack [z, gx/norm, gy/norm, 1/norm] so crossing-point surface normals are sampled in the same pass!
    terrain_pack = torch.cat([z_m, gx / norm_denom, gy / norm_denom, 1.0 / norm_denom], dim=1)  # (B, 4, H, W)

    times = torch.arange(1, n_samples + 1, device=device, dtype=torch.float32) / float(n_samples + 1)
    scale_x = 2.0 / max(1.0, float(W - 1))
    scale_y = 2.0 / max(1.0, float(H - 1))

    min_c = torch.full((B, 1, H, W), 1e6, device=device, dtype=torch.float32)
    t_at_min = torch.full((B, 1, H, W), 0.5, device=device, dtype=torch.float32)
    max_slope_obs = torch.full((B, 1, H, W), -1e4, device=device, dtype=torch.float32)
    max_slope_obs_clean = torch.full((B, 1, H, W), -1e4, device=device, dtype=torch.float32)
    under_count = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    soft_m = torch.full((B, 1, H, W), -1e9, device=device, dtype=torch.float32)
    soft_denom = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    soft_num = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    has_clean_hor = False
    crossings = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    itu_loss_415 = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    cos_inc_sum = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    prev_under = torch.zeros((B, 1, H, W), device=device, dtype=torch.bool)

    for start in range(0, n_samples, chunk_size):
        t_ch = times[start : start + chunk_size]
        S = len(t_ch)
        t_v = t_ch.view(1, S, 1, 1)
        rr = tr + t_v * dr
        cc = tc + t_v * dc
        grid = torch.stack((cc * scale_x - 1.0, rr * scale_y - 1.0), dim=-1).view(B, S * H, W, 2)

        sampled = F.grid_sample(
            terrain_pack, grid, mode="bilinear", padding_mode="border", align_corners=True
        ).view(B, 4, S, H, W)
        z_gnd = sampled[:, 0]  # (B, S, H, W)
        nx_s = -sampled[:, 1]
        ny_s = -sampled[:, 2]
        nz_s = sampled[:, 3]

        z_ray = z0 + t_v * dz
        above = z_ray - z_gnd  # (B, S, H, W)

        # Primary minimum clearance & exact argmin fractional distance t_at_min (256x256, 128 steps!)
        ch_min, ch_arg = above.min(dim=1, keepdim=True)
        better = ch_min < min_c
        min_c = torch.where(better, ch_min, min_c)
        t_best = t_ch[ch_arg.squeeze(1)].unsqueeze(1)
        t_at_min = torch.where(better, t_best, t_at_min)

        # Exact 128-step angular horizon slope max (256x256!)
        slope_obs = (z_gnd - z0) / (t_v * d_horiz).clamp_min(1.0)
        max_slope_obs = torch.maximum(max_slope_obs, slope_obs.amax(dim=1, keepdim=True))

        # Interior-only horizon max (t in [0.05, 0.94]) excluding RX's own ground at t=0.9922
        m_hor = (t_ch >= 0.05) & (t_ch <= 0.94)
        if bool(m_hor.any()):
            has_clean_hor = True
            max_slope_obs_clean = torch.maximum(max_slope_obs_clean, slope_obs[:, m_hor].amax(dim=1, keepdim=True))

        # Streaming numerically stable soft-argmin over interior t in [0.06, 0.94] (temp=0.20 m)
        m_soft = (t_ch >= 0.06) & (t_ch <= 0.94)
        if bool(m_soft.any()):
            logits = -above[:, m_soft] / 0.20
            t_sub = t_ch[m_soft].view(1, -1, 1, 1)
            chunk_m = logits.amax(dim=1, keepdim=True)
            new_m = torch.maximum(soft_m, chunk_m)
            scale_old = torch.exp((soft_m - new_m).clamp_min(-80.0))
            w_chunk = torch.exp((logits - new_m).clamp_min(-80.0))
            soft_denom = soft_denom * scale_old + w_chunk.sum(dim=1, keepdim=True)
            soft_num = soft_num * scale_old + (w_chunk * t_sub).sum(dim=1, keepdim=True)
            soft_m = new_m

        # Exact surface crossings + crossing-angle ITU-R P.2040 10 m lossy regolith slab loss!
        under = above < 0.0
        under_count = under_count + under.float().sum(dim=1, keepdim=True)
        prev_cat = torch.cat([prev_under, under[:, :-1]], dim=1)
        crossed = under != prev_cat  # (B, S, H, W)
        crossings = crossings + crossed.float().sum(dim=1, keepdim=True)
        prev_under = under[:, -1:]

        if bool(crossed.any()):
            cos_k = (kx * nx_s + ky * ny_s + kz * nz_s).abs()
            loss_k = _itu_slab_crossing_loss_415_db(cos_k)
            c_f = crossed.float()
            itu_loss_415 = itu_loss_415 + (loss_k * c_f).sum(dim=1, keepdim=True)
            cos_inc_sum = cos_inc_sum + (cos_k * c_f).sum(dim=1, keepdim=True)

    # Close any ray still underground on the last interior sample (RX probe is at +1 m above ground)
    if bool(prev_under.any()):
        crossings = crossings + prev_under.float()
        # Exit crossing happens right near RX normal
        cos_rx = (kx * (-gx / norm_denom) + ky * (-gy / norm_denom) + kz * (1.0 / norm_denom)).abs()
        itu_loss_415 = itu_loss_415 + _itu_slab_crossing_loss_415_db(cos_rx) * prev_under.float()
        cos_inc_sum = cos_inc_sum + cos_rx * prev_under.float()

    # Zero-distance TX pixel has exact clear LOS (clearance = min(tx_h, rx_h) = 1.0 m)
    is_tx = (dr == 0.0) & (dc == 0.0)
    min_c = torch.where(is_tx, torch.full_like(min_c, rx_h), min_c)

    buried_m = (under_count / float(n_samples)) * d_horiz
    buried_m = torch.where(is_tx, torch.zeros_like(buried_m), buried_m)
    buried_m_norm = (buried_m / 60.0).clamp(0.0, 2.0)
    chord_att_norm = 1.0 - torch.exp(-buried_m / 15.0)

    slope_rx = (z1 - z0) / d_horiz
    fresnel_ang_58 = torch.sqrt(WAVELENGTH_58_M / d_horiz).clamp_min(1e-3)
    fresnel_ang_415 = torch.sqrt(WAVELENGTH_415_M / d_horiz).clamp_min(1e-3)
    horizon_margin_58 = (torch.asinh((slope_rx - max_slope_obs) / fresnel_ang_58) / 3.0).clamp(-3.0, 3.0)
    eff_max_slope_clean = max_slope_obs_clean if has_clean_hor else max_slope_obs
    horizon_58_clean = (torch.asinh((slope_rx - eff_max_slope_clean) / fresnel_ang_58) / 3.0).clamp(-3.0, 3.0)
    horizon_415_clean = (torch.asinh((slope_rx - eff_max_slope_clean) / fresnel_ang_415) / 3.0).clamp(-3.0, 3.0)
    t_at_min_soft = torch.where(soft_denom > 0.0, soft_num / soft_denom.clamp_min(1e-12), t_at_min)
    t_at_min_soft = torch.where(is_tx, torch.full_like(t_at_min_soft, 0.5), t_at_min_soft)
    mean_crossing_cos = torch.where(crossings > 0.0, cos_inc_sum / crossings.clamp_min(1.0), torch.ones_like(crossings))

    # Subpixel 4-corner D4-symmetric ray-casting for true triangle-area grazing occlusion (Lever 1!)
    if subpixel_steps > 0:
        sub_offs = ((-0.45, -0.45), (-0.45, 0.45), (0.45, -0.45), (0.45, 0.45))
        t_sub = torch.linspace(0.015, 0.985, subpixel_steps, device=device, dtype=torch.float32)
        sub_mins = []
        for or_, oc_ in sub_offs:
            rr_end = (rows + or_).clamp(0.0, float(H - 1))
            cc_end = (cols + oc_).clamp(0.0, float(W - 1))
            end_grid = torch.stack((cc_end * scale_x - 1.0, rr_end * scale_y - 1.0), dim=-1).squeeze(1)
            z_end = F.grid_sample(z_m, end_grid, mode="bilinear", padding_mode="border", align_corners=True) + rx_h
            dr_s = rr_end - tr
            dc_s = cc_end - tc
            dz_s = z_end - z0
            c_min_s = torch.full((B, 1, H, W), 1e6, device=device, dtype=torch.float32)
            for s0 in range(0, subpixel_steps, chunk_size):
                ts = t_sub[s0 : s0 + chunk_size]
                ns = len(ts)
                tv = ts.view(1, ns, 1, 1)
                g_s = torch.stack(((tc + tv * dc_s) * scale_x - 1.0, (tr + tv * dr_s) * scale_y - 1.0), dim=-1)
                z_gs = F.grid_sample(
                    z_m, g_s.view(B, ns * H, W, 2), mode="bilinear", padding_mode="border", align_corners=True
                ).view(B, ns, H, W)
                c_min_s = torch.minimum(c_min_s, (z0 + tv * dz_s - z_gs).amin(dim=1, keepdim=True))
            sub_mins.append(torch.where(is_tx, torch.full_like(c_min_s, rx_h), c_min_s))
        sub_stack = torch.cat([min_c, *sub_mins], dim=1)  # (B, 5, H, W)
    else:
        sub_stack = min_c

    return {
        "clearance_m": min_c,
        "crossings": crossings,
        "itu_loss_415_db": itu_loss_415,
        "mean_crossing_cos": mean_crossing_cos,
        "t_at_min": t_at_min,
        "horizon_margin_58": horizon_margin_58,
        "buried_m_norm": buried_m_norm,
        "chord_att_norm": chord_att_norm,
        "horizon_58_clean": horizon_58_clean,
        "horizon_415_clean": horizon_415_clean,
        "t_at_min_soft": t_at_min_soft,
        "subpixel_clearances": sub_stack,
        "d_horiz": d_horiz,
        "d_3d": d_3d,
        "dr": dr,
        "dc": dc,
        "gy": gy,
        "gx": gx,
    }


# =========================================================================
# 3. Clean Simulator-Exact Feature Modules (All Audit Bugs Fixed)
# =========================================================================

class TopographicScaleSpace(nn.Module):
    """4-octave separable Gaussian D-DoG scale space (strictly D4-equivariant)."""
    def __init__(self, octaves: int = 4):
        super().__init__()
        self.octaves = octaves
        sigmas = [1.0 * (2.0 ** (k * 0.5)) for k in range(octaves + 1)]
        for i, sigma in enumerate(sigmas):
            radius = max(1, int(math.ceil(2.5 * sigma)))
            coords = torch.arange(-radius, radius + 1, dtype=torch.float32)
            k = torch.exp(-0.5 * (coords / sigma).square())
            k = k / k.sum()
            self.register_buffer(f"kx_{i}", k.view(1, 1, 1, -1))
            self.register_buffer(f"ky_{i}", k.view(1, 1, -1, 1))
        self.n_scales = len(sigmas)

    def forward(self, dem: torch.Tensor) -> torch.Tensor:
        smoothed = []
        for i in range(self.n_scales):
            kx = getattr(self, f"kx_{i}")
            ky = getattr(self, f"ky_{i}")
            px = kx.shape[-1] // 2
            py = ky.shape[-2] // 2
            s = F.conv2d(F.pad(dem, (px, px, 0, 0), mode="replicate"), kx)
            s = F.conv2d(F.pad(s, (0, 0, py, py), mode="replicate"), ky)
            smoothed.append(s)
        return torch.cat([(smoothed[i + 1] - smoothed[i]) * 10.0 for i in range(self.octaves)], dim=1)


class BouncePointSpecularAndIncidence(nn.Module):
    """Simulator-exact 3D specular bounce & incidence features (5 ch, Audit P1-06 fixed).

    Fixes:
      - Evaluates reflection normal & visibility at the actual ground bounce point
        t_spec = h_tx / (h_tx + h_rx) = 0.75 along TX->RX (rather than at the RX pixel).
      - Removes the dimensional unit bug (`std_sin / WAVELENGTH_58_M`).
    """
    def __init__(self, eps_r: float = REGOLITH_EPS_R, h_tx: float = 3.0, h_rx: float = 1.0):
        super().__init__()
        self.eps_r = eps_r
        self.h_tx = h_tx
        self.h_rx = h_rx
        self.t_spec = h_tx / (h_tx + h_rx)  # 0.75 from TX = 0.25 from RX
        k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 16.0
        self.register_buffer("sym_k", k.view(1, 1, 3, 3))

    def forward(
        self,
        z_m: torch.Tensor,
        tx_rc: torch.Tensor,
        dr: torch.Tensor,
        dc: torch.Tensor,
        d_horiz: torch.Tensor,
        d_3d: torch.Tensor,
        clearance_m: torch.Tensor,
        gy: torch.Tensor,
        gx: torch.Tensor,
        tx_sub_rc: torch.Tensor | None = None,
        tx_h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = z_m.shape
        device = z_m.device
        b_idx = torch.arange(B, device=device)
        z_tx = z_m[b_idx, 0, tx_rc[:, 0].long(), tx_rc[:, 1].long()].view(B, 1, 1, 1)
        h_tx = self.h_tx if tx_h is None else tx_h
        t_spec = self.t_spec if tx_h is None else h_tx / (h_tx + self.h_rx).clamp_min(0.1)
        dz_direct = (z_m + self.h_rx) - (z_tx + h_tx)

        # 1. 3D slant-range FSPL correction
        fspl_3d_corr = (20.0 * torch.log10(d_3d / d_horiz)) / 5.0

        # 2. Sample terrain normal at specular bounce point t_spec = 0.75 along TX -> RX
        if tx_sub_rc is not None:
            tr = tx_sub_rc[:, 0].float().view(B, 1, 1, 1)
            tc = tx_sub_rc[:, 1].float().view(B, 1, 1, 1)
        else:
            tr = tx_rc[:, 0].float().view(B, 1, 1, 1)
            tc = tx_rc[:, 1].float().view(B, 1, 1, 1)
        rr_b = tr + t_spec * dr
        cc_b = tc + t_spec * dc
        grid_b = torch.stack(
            (cc_b * (2.0 / max(1.0, W - 1.0)) - 1.0, rr_b * (2.0 / max(1.0, H - 1.0)) - 1.0),
            dim=-1,
        ).squeeze(1)
        g_pack = torch.cat([gx, gy], dim=1)
        gb = F.grid_sample(g_pack, grid_b, mode="bilinear", padding_mode="border", align_corners=True)
        gx_b, gy_b = gb[:, 0:1], gb[:, 1:2]
        n_b = torch.sqrt(1.0 + gx_b.square() + gy_b.square())
        # Incoming grazing angle at bounce point (approximate ray from TX+3m to bounce ground)
        sin_psi_b = ((-dc * gx_b - dr * gy_b + (h_tx + self.h_rx)) / (d_3d * n_b)).abs().clamp(0.02, 1.0)
        rv_sq = _fresnel_rv_sq(sin_psi_b, self.eps_r)

        # 3. Incoherent 2-ray specular gain (Sionna specular fraction 1 - S^2 = 0.6006)
        los_gate = hermite_smoothstep(clearance_m, -0.15, 0.35)
        two_ray_gain_db = -10.0 * torch.log10((1.0 + REGOLITH_SPECULAR_FRAC * rv_sq * los_gate).clamp_min(1e-4)) / 6.0

        # 4. RX-facet single-hit Jacobian sensitivity log10(1 / |k . n_rx|) / 1.7 (H34)
        n_rx = torch.sqrt(1.0 + gx.square() + gy.square())
        abs_cos_rx = ((-dc * gx - dr * gy + dz_direct) / (d_3d * n_rx)).abs().clamp(0.02, 1.0)
        inv_cos_theta_n = (-torch.log10(abs_cos_rx)) / 1.7

        # 5. Dimensionless local grazing-angle spread (unit-consistent, no / WAVELENGTH_58_M!)
        s_pad = F.pad(abs_cos_rx, (1, 1, 1, 1), mode="replicate")
        mean_s = F.conv2d(s_pad, self.sym_k)
        var_s = F.conv2d(F.pad(abs_cos_rx - mean_s, (1, 1, 1, 1), mode="replicate").square(), self.sym_k)
        subfacet_tilt = (torch.sqrt(var_s + 1e-8) * 5.0).clamp(0.0, 2.0)

        spec_feats = torch.cat([fspl_3d_corr, rv_sq, two_ray_gain_db, inv_cos_theta_n, subfacet_tilt], dim=1)
        return spec_feats, rv_sq


class HermiteSubpixelMeshGeometry(nn.Module):
    """C^1 Hermite subpixel triangle-area & centroid mesh geometry (5 ch, Lever 1 + P0-05 fixed).

    Combines true subpixel ray-traced corner clearances (5 samples/pixel) with the 8-centroid
    barycentric stencil using C^1 `hermite_smoothstep` transitions (replacing sharp sigmoids).
    """
    def __init__(self):
        super().__init__()
        offsets = [
            (-1.0 / 3.0, -2.0 / 3.0), (-2.0 / 3.0, -1.0 / 3.0),
            (-1.0 / 3.0, +2.0 / 3.0), (-2.0 / 3.0, +1.0 / 3.0),
            (+1.0 / 3.0, -2.0 / 3.0), (+2.0 / 3.0, -1.0 / 3.0),
            (+1.0 / 3.0, +2.0 / 3.0), (+2.0 / 3.0, +1.0 / 3.0),
        ]
        kernels = []
        for dr, dc in offsets:
            k = torch.zeros(3, 3, dtype=torch.float32)
            r_idx = 0 if dr < 0 else 2
            c_idx = 0 if dc < 0 else 2
            ar, ac = abs(dr), abs(dc)
            k[1, 1] = (1.0 - ar) * (1.0 - ac)
            k[r_idx, 1] = ar * (1.0 - ac)
            k[1, c_idx] = (1.0 - ar) * ac
            k[r_idx, c_idx] = ar * ac
            kernels.append(k)
        self.register_buffer("centroid_kernels", torch.stack(kernels, dim=0).unsqueeze(1))

    def forward(
        self,
        clearance_m: torch.Tensor,
        z_m: torch.Tensor,
        subpixel_clearances: torch.Tensor,
        return_sig: bool = False,
        t_at_min_soft: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        c_pad = F.pad(clearance_m, (1, 1, 1, 1), mode="replicate")
        z_pad = F.pad(z_m, (1, 1, 1, 1), mode="replicate")
        c_cent = F.conv2d(c_pad, self.centroid_kernels)
        z_cent = F.conv2d(z_pad, self.centroid_kernels)
        if t_at_min_soft is not None:
            obs_scale = (1.0 - t_at_min_soft).clamp(0.05, 0.95)
            c_tri = c_cent + obs_scale * (z_cent - z_m)
        else:
            c_tri = c_cent + 0.5 * (z_cent - z_m)

        # Fuse true subpixel ray-traced clearances (5 pts) with 8-centroid facet stencil via C^1 Hermite
        p_sub = hermite_smoothstep(subpixel_clearances, -0.25, 0.25).mean(dim=1, keepdim=True)
        p_cent = hermite_smoothstep(c_tri, -0.25, 0.25).mean(dim=1, keepdim=True)
        mesh_frac_lit = 0.60 * p_sub + 0.40 * p_cent

        all_c = torch.cat([subpixel_clearances, c_tri], dim=1)
        mesh_min_c = all_c.amin(dim=1, keepdim=True).clamp(-20.0, 20.0) / 20.0
        mesh_c_std = (all_c.std(dim=1, keepdim=True, unbiased=False) / 5.0).clamp_max(2.0)

        mean_c = subpixel_clearances.mean(dim=1, keepdim=True)
        gy_c, gx_c = central_gradients(mean_c)
        signed_edt = (mean_c / (2.0 * torch.sqrt(gy_c.square() + gx_c.square() + 0.04))).clamp(-2.0, 2.0)
        c_laplacian = ((clearance_m - c_tri.mean(dim=1, keepdim=True)) / 2.0).clamp(-2.0, 2.0)

        mesh_feats = torch.cat([mesh_frac_lit, mesh_min_c, mesh_c_std, signed_edt, c_laplacian], dim=1)
        if return_sig:
            mesh_frac_lit_sig = torch.sigmoid(c_tri / 0.15).mean(dim=1, keepdim=True)
            return mesh_feats, mesh_frac_lit_sig
        return mesh_feats


class BistaticAndTwoBounceRadiosity(nn.Module):
    """Fixed 96x96 16-azimuth x 16-step 1-bounce + 2-bounce bistatic radiosity & Expected-Sionna (10 ch).

    Audit fixes applied:
      - Pixel-center normalized `base_grid = (2*arange+1)/Hs - 1` matching `align_corners=False` (P1-02).
      - Removes the `r_scale.clamp(0.05, 8.0)` cap at 99 m (P1-02).
      - Uses positive `g_par = +(gy*ur + gx*uc)` and 3D `d_3d` attenuation for TX-facing walls (P0-05).
      - Runs Pass 2 (2-bounce crater-bowl radiosity) reusing the exact same 16x16 sampling grids.
    """
    def __init__(self, grid_size: int = 96, n_azimuths: int = 16, n_steps: int = 16):
        super().__init__()
        self.grid_size = grid_size
        self.n_azimuths = n_azimuths
        self.n_steps = n_steps

        angles = torch.arange(n_azimuths, dtype=torch.float32) * (2.0 * math.pi / n_azimuths)
        self.register_buffer("dir_r", torch.sin(angles))
        self.register_buffer("dir_c", torch.cos(angles))

        u = torch.linspace(0.0, 1.0, n_steps, dtype=torch.float32)
        radii_m = 2.5 + 101.5 * (0.45 * u + 0.55 * u.square())
        self.register_buffer("radii_m", radii_m)

        # Precompute exact pixel-center base_grid for align_corners=False
        yy = (2.0 * torch.arange(grid_size, dtype=torch.float32) + 1.0) / float(grid_size) - 1.0
        xx = (2.0 * torch.arange(grid_size, dtype=torch.float32) + 1.0) / float(grid_size) - 1.0
        gy_b, gx_b = torch.meshgrid(yy, xx, indexing="ij")
        self.register_buffer("base_grid", torch.stack([gx_b, gy_b], dim=-1))  # (Hs, Ws, 2)

    def forward(
        self,
        z_m: torch.Tensor,
        clearance_m: torch.Tensor,
        g_par_raw: torch.Tensor,
        d_3d: torch.Tensor,
        dr: torch.Tensor,
        dc: torch.Tensor,
        d_horiz: torch.Tensor,
        gy: torch.Tensor,
        gx: torch.Tensor,
        itu_loss_415_db: torch.Tensor,
        opaque_58_gate: torch.Tensor,
        rv_sq: torch.Tensor,
        mesh_frac_lit: torch.Tensor,
        mesh_frac_lit_sig: torch.Tensor | None = None,
        opaque_58_soft: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        B, _, H, W = z_m.shape
        device = z_m.device
        Hs = Ws = self.grid_size
        K = self.n_azimuths

        p_los = 0.5 * hermite_smoothstep(clearance_m, -0.20, 0.30) + 0.5 * mesh_frac_lit
        # Positive g_par_raw = slope rising away from TX = facing TX! (Fixes P0-05 sign bug)
        cos_in = (0.20 + F.relu(g_par_raw / 5.0)).clamp(0.05, 2.5)
        tx_atten = 1.0 / (1.0 + (d_3d / 32.0).square())
        s_lit = p_los * cos_in * tx_atten

        ur_tx = dr / d_horiz
        uc_tx = dc / d_horiz

        pack_in = F.interpolate(
            torch.cat([z_m, s_lit, gy, gx, ur_tx, uc_tx], dim=1),
            size=(Hs, Ws),
            mode="bilinear",
            align_corners=False,
        )
        z_s = pack_in[:, 0:1]
        gy_s = pack_in[:, 2:3]
        gx_s = pack_in[:, 3:4]
        z_rx_probe = z_s + 1.0

        dr_k = self.dir_r.view(K, 1, 1)
        dc_k = self.dir_c.view(K, 1, 1)

        step_grids = []
        for s_idx in range(self.n_steps):
            dist_m = self.radii_m[s_idx]
            shift_y = dr_k * (dist_m * 2.0 / float(H))
            shift_x = dc_k * (dist_m * 2.0 / float(W))
            gx_k = (self.base_grid[:, :, 0].unsqueeze(0) + shift_x).clamp(-1.0, 1.0)
            gy_k = (self.base_grid[:, :, 1].unsqueeze(0) + shift_y).clamp(-1.0, 1.0)
            grid_k = torch.stack([gx_k, gy_k], dim=-1).view(1, K * Hs, Ws, 2).expand(B, -1, -1, -1)
            step_grids.append((dist_m, grid_k))

        # Pass 1: 1-bounce Lambertian + specular gather
        max_slope = torch.full((B, K, Hs, Ws), -10.0, device=device, dtype=torch.float32)
        lambert_near = torch.zeros((B, 1, Hs, Ws), device=device, dtype=torch.float32)
        lambert_far = torch.zeros((B, 1, Hs, Ws), device=device, dtype=torch.float32)
        spec_bounce = torch.zeros((B, 1, Hs, Ws), device=device, dtype=torch.float32)
        vis_lit_acc = torch.zeros((B, 1, Hs, Ws), device=device, dtype=torch.float32)
        flux_r = torch.zeros((B, 1, Hs, Ws), device=device, dtype=torch.float32)
        flux_c = torch.zeros((B, 1, Hs, Ws), device=device, dtype=torch.float32)

        for s_idx, (dist_m, grid_k) in enumerate(step_grids):
            sampled = F.grid_sample(
                pack_in, grid_k, mode="bilinear", padding_mode="border", align_corners=False
            ).view(B, 6, K, Hs, Ws)
            z_w, s_w, gy_w, gx_w, ur_w, uc_w = (sampled[:, j] for j in range(6))

            elev_slope = (z_w + 0.5 - z_rx_probe) / dist_m
            vis_prob = torch.sigmoid((elev_slope - max_slope) * 9.0)
            max_slope = torch.maximum(max_slope, elev_slope)

            cos_out = torch.sigmoid((gy_w * dr_k + gx_w * dc_k) * 2.0)
            radial_w = 1.0 / (1.0 + (dist_m / 22.0).square())
            contrib = s_w * vis_prob * cos_out * radial_w
            c_mean = contrib.mean(dim=1, keepdim=True)
            if s_idx < 6:
                lambert_near = lambert_near + c_mean
            else:
                lambert_far = lambert_far + c_mean

            bis_r = -ur_w - dr_k
            bis_c = -uc_w - dc_k
            bis_n = torch.hypot(bis_r, bis_c).clamp_min(1e-3)
            n_h = torch.hypot(gy_w, gx_w).clamp_min(0.1)
            spec_align = ((-gy_w * (bis_r / bis_n) - gx_w * (bis_c / bis_n)) / n_h).clamp(0.0, 1.0).pow(4)
            spec_bounce = spec_bounce + (contrib * spec_align * n_h.clamp(0.0, 2.0)).mean(dim=1, keepdim=True)
            vis_lit_acc = vis_lit_acc + (vis_prob * (s_w > 0.05).float()).mean(dim=1, keepdim=True)
            flux_r = flux_r + (contrib * dr_k).mean(dim=1, keepdim=True)
            flux_c = flux_c + (contrib * dc_k).mean(dim=1, keepdim=True)

        # Pass 2: 2-bounce crater-bowl radiosity over 1-bounce illuminated scatterers (fixed g_par!)
        s_1bounce = lambert_near + lambert_far
        pack_2 = torch.cat([z_s, s_1bounce, gy_s, gx_s], dim=1)
        max_slope_2 = torch.full((B, K, Hs, Ws), -10.0, device=device, dtype=torch.float32)
        rad2_near = torch.zeros((B, 1, Hs, Ws), device=device, dtype=torch.float32)
        rad2_far = torch.zeros((B, 1, Hs, Ws), device=device, dtype=torch.float32)
        for s_idx, (dist_m, grid_k) in enumerate(step_grids):
            samp2 = F.grid_sample(
                pack_2, grid_k, mode="bilinear", padding_mode="border", align_corners=False
            ).view(B, 4, K, Hs, Ws)
            z_w2, s_w2, gy_w2, gx_w2 = samp2[:, 0], samp2[:, 1], samp2[:, 2], samp2[:, 3]
            elev2 = (z_w2 + 0.5 - z_rx_probe) / dist_m
            vis2 = torch.sigmoid((elev2 - max_slope_2) * 9.0)
            max_slope_2 = torch.maximum(max_slope_2, elev2)
            cos2 = torch.sigmoid((gy_w2 * dr_k + gx_w2 * dc_k) * 2.0)
            c2 = (s_w2 * vis2 * cos2 / (1.0 + (dist_m / 22.0).square())).mean(dim=1, keepdim=True)
            if s_idx < 6:
                rad2_near = rad2_near + c2
            else:
                rad2_far = rad2_far + c2

        up = lambda t: F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)
        l_near_up = up(lambert_near)
        l_far_up = up(lambert_far)
        spec_up = up(spec_bounce)

        b_near = torch.log1p(12.0 * l_near_up)
        b_far = torch.log1p(12.0 * l_far_up)
        b_spec = torch.log1p(20.0 * spec_up)
        b_vis_frac = (up(vis_lit_acc) / self.n_steps).clamp(0.0, 1.0)
        rx_normal_align = ((-gy * up(flux_r) - gx * up(flux_c)) * 8.0).clamp(-2.0, 2.0)
        b2_near = torch.log1p(12.0 * up(rad2_near))
        b2_far = torch.log1p(12.0 * up(rad2_far))

        # Analytical Expected-Sionna Linear-Power Solver (no 99 m r_scale cap!)
        p_direct_415 = (
            p_los * (1.0 + REGOLITH_SPECULAR_FRAC * rv_sq)
            + (1.0 - p_los) * torch.pow(10.0, (-itu_loss_415_db - 4.0 * (1.0 - p_los)) / 10.0)
        ).clamp_min(1e-7)
        p_direct_58 = (
            p_los * (1.0 + REGOLITH_SPECULAR_FRAC * rv_sq)
            + (1.0 - p_los) * (1.0 - opaque_58_gate) * 0.05
        ).clamp_min(1e-8)

        # Uncapped relative distance ratio (smoothly bounded only at extreme 362m corners -> ~107)
        r_scale = (d_3d / 35.0).square().clamp(0.05, 120.0)
        s_diff_w = (REGOLITH_SCATTER_S ** 2) / math.pi  # ~0.127 Lambertian scatter factor
        p_bist_415 = r_scale * (
            0.35 * s_diff_w * (l_near_up + 0.7 * l_far_up) + 0.13 * REGOLITH_SPECULAR_FRAC * spec_up
        ).clamp_min(1e-7)
        p_bist_58 = r_scale * (
            0.28 * s_diff_w * (l_near_up + 0.6 * l_far_up) + 0.15 * REGOLITH_SPECULAR_FRAC * spec_up
        ).clamp_min(1e-8)

        p_tot_415 = p_direct_415 + p_bist_415
        p_tot_58 = p_direct_58 + p_bist_58
        exp_415_res = (-10.0 * torch.log10(p_tot_415) / 20.0).clamp(-0.5, 3.5)
        exp_58_res = (-10.0 * torch.log10(p_tot_58) / 20.0).clamp(-0.5, 4.0)
        bist_dom_58 = (p_bist_58 / p_tot_58.clamp_min(1e-8)).clamp(0.0, 1.0)

        bistatic_out = torch.cat(
            [b_near, b_far, b_spec, b_vis_frac, rx_normal_align, b2_near, b2_far, exp_415_res, exp_58_res, bist_dom_58],
            dim=1,
        )
        if mesh_frac_lit_sig is not None and opaque_58_soft is not None:
            p_los_clean = 0.5 * (1.0 - opaque_58_soft) + 0.5 * mesh_frac_lit_sig
            p_direct_58_clean = (
                p_los_clean * (1.0 + REGOLITH_SPECULAR_FRAC * rv_sq)
                + (1.0 - p_los_clean) * (1.0 - opaque_58_soft) * 0.05
            ).clamp_min(1e-8)
            p_tot_58_clean = p_direct_58_clean + p_bist_58
            exp_58_res_clean = (-10.0 * torch.log10(p_tot_58_clean) / 20.0).clamp(-1.0, 3.0)
            return bistatic_out, exp_58_res_clean
        return bistatic_out


# =========================================================================
# 4. Complete Hoisted Static Physics Feature Extractor (46 Channels, No S1)
# =========================================================================

class LunarPhysicsExtractor(nn.Module):
    """Computes the complete 46-channel D4-equivariant static physics tensor ONCE per map on GPU.

    Channel layout (46 channels total; ONLY indices 2, 3 are 2D vector components dr_norm, dc_norm):
      Group 1 (9 ch):  dem/100, tx_onehot, dr/256, dc/256, (fspl415-70)/20, clip(c,-20,20)/20,
                       min(xing,8)/8, itu_slab_415/35, min(|grad|,10)/10
      Group 2 (13 ch): hp1, hp2, hp4, grazing_angle, fresnel_415, fresnel_58, graz_narrow,
                       dog(4), g_perp_abs, g_par
      Group 3 (5 ch):  BouncePointSpecularAndIncidence (fspl_3d, rv_sq, 2ray_db, inv_cos_rx, tilt)
      Group 4 (5 ch):  HermiteSubpixelMeshGeometry (mesh_frac_lit, min_c, c_std, signed_edt, lap)
      Group 5 (4 ch):  ITU-R P.2040 Slab & Grazing Crest (opaque_58, mean_xing_cos, t_at_min, horizon_58)
      Group 6 (10 ch): BistaticAndTwoBounceRadiosity (1-bounce 5ch + 2-bounce 2ch + Exp-Sionna 3ch)
    """
    OUT_CHANNELS = 46

    def __init__(
        self,
        n_ray_samples: int = 128,
        subpixel_steps: int = 48,
        bistatic_grid: int = 96,
        subpixel_align: bool = False,
        exact_tx_z: bool = False,
    ):
        super().__init__()
        self.exact_tx_z = bool(exact_tx_z)
        self.n_ray_samples = n_ray_samples
        self.subpixel_steps = subpixel_steps
        self.subpixel_align = bool(subpixel_align)
        self.scale_space = TopographicScaleSpace(octaves=4)
        self.spec_phys = BouncePointSpecularAndIncidence()
        self.mesh_phys = HermiteSubpixelMeshGeometry()
        self.bistatic = BistaticAndTwoBounceRadiosity(grid_size=bistatic_grid, n_azimuths=16, n_steps=16)

    @torch.no_grad()
    def forward(
        self,
        hm: torch.Tensor,
        tx_rc: torch.Tensor,
        tx_sub_rc: torch.Tensor | None = None,
    ) -> PhysicsBundle:
        """Args: hm (B, 1, H, W) metres, tx_rc (B, 2) int64 (row, col)."""
        z_m = hm.float()
        B, _, H, W = z_m.shape
        device = z_m.device

        if tx_sub_rc is not None:
            tx_sub = tx_sub_rc.to(device=device, dtype=torch.float32)
        elif self.subpixel_align:
            tx_sub = torch.stack((tx_rc[:, 0].float() + 0.5, tx_rc[:, 1].float() - 0.5), dim=1)
        else:
            tx_sub = None

        tx_h = exact_tx_height(z_m, tx_rc) if self.exact_tx_z else None
        rays = trace_rays_gpu(
            z_m,
            tx_rc,
            tx_h=3.0 if tx_h is None else tx_h,
            n_samples=self.n_ray_samples,
            subpixel_steps=self.subpixel_steps,
            subpixel_align=self.subpixel_align,
            tx_sub_rc=tx_sub,
        )
        c_m = rays["clearance_m"]
        crossings = rays["crossings"]
        itu_415_db = rays["itu_loss_415_db"]
        mean_xing_cos = rays["mean_crossing_cos"]
        t_at_min = rays["t_at_min"]
        horizon_58 = rays["horizon_margin_58"]
        d_horiz = rays["d_horiz"]
        d_3d = rays["d_3d"]
        dr = rays["dr"]
        dc = rays["dc"]
        gy = rays["gy"]
        gx = rays["gx"]

        # Exact 3D FSPL priors (dB) matching lunar.geometry.fspl_db
        fspl_415 = 20.0 * torch.log10((4.0 * math.pi * d_3d.clamp_min(1.0)) / WAVELENGTH_415_M)
        fspl_58 = fspl_415 + FSPL_DELTA_58_MINUS_415_DB
        prior = torch.cat([fspl_415, fspl_58], dim=1)

        tx_onehot = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
        b_idx = torch.arange(B, device=device)
        tx_onehot[b_idx, 0, tx_rc[:, 0].long(), tx_rc[:, 1].long()] = 1.0

        dem = z_m / 100.0
        dr_norm = dr / float(H)
        dc_norm = dc / float(W)
        grad_mag = torch.hypot(gx, gy).clamp_max(10.0) / 10.0

        # Group 1 (9 ch)
        group1 = torch.cat(
            [
                dem,
                tx_onehot,
                dr_norm,
                dc_norm,
                (fspl_415 - 70.0) / 20.0,
                c_m.clamp(-20.0, 20.0) / 20.0,
                crossings.clamp_max(8.0) / 8.0,
                (itu_415_db / 35.0).clamp(0.0, 3.0),
                grad_mag,
            ],
            dim=1,
        )

        # Group 2 (13 ch): isotropic highpass + Fresnel/grazing + D-DoG + ray-aligned polar gradients
        hp1 = (z_m - gaussian_blur_reflect(z_m, 1.0)) / 10.0
        hp2 = (z_m - gaussian_blur_reflect(z_m, 2.0)) / 10.0
        hp4 = (z_m - gaussian_blur_reflect(z_m, 4.0)) / 10.0
        graz_angle = torch.atan2(c_m, d_horiz) * (180.0 / math.pi) / 15.0
        fres_415 = torch.asinh(c_m / torch.sqrt((WAVELENGTH_415_M * d_horiz) / 4.0).clamp_min(0.1)) / 3.0
        fres_58 = torch.asinh(c_m / torch.sqrt((WAVELENGTH_58_M * d_horiz) / 4.0).clamp_min(0.1)) / 3.0
        graz_narrow = torch.exp(-((c_m - 0.125) / 0.20).square())
        dog_feats = self.scale_space(dem)

        ur = dr / d_horiz
        uc = dc / d_horiz
        g_par_raw = (gy * ur + gx * uc).clamp(-15.0, 15.0)
        g_par = g_par_raw / 5.0
        g_perp = (-gy * uc + gx * ur).abs().clamp(0.0, 15.0) / 5.0
        group2 = torch.cat(
            [hp1, hp2, hp4, graz_angle, fres_415, fres_58, graz_narrow, dog_feats, g_perp, g_par], dim=1
        )

        # Group 3 (5 ch): bounce-point specular & incidence
        spec_feats, rv_sq = self.spec_phys(z_m, tx_rc, dr, dc, d_horiz, d_3d, c_m, gy, gx, tx_sub_rc=tx_sub, tx_h=tx_h)

        # Group 4 (5 ch): C^1 Hermite subpixel mesh geometry (+ smooth sigmoid lit frac for band58_extra)
        mesh_feats, mesh_frac_lit_sig = self.mesh_phys(
            c_m,
            z_m,
            rays["subpixel_clearances"],
            return_sig=True,
            t_at_min_soft=rays["t_at_min_soft"] if self.subpixel_align else None,
        )
        mesh_frac_lit = mesh_feats[:, 0:1]

        # Group 5 (4 ch): ITU 5.8 opacity, mean crossing cos, full-res 128-step crest & horizon
        soft_shadow = 1.0 - hermite_smoothstep(c_m, -0.35, 0.15)
        opaque_58_gate = (1.0 - torch.exp(-2.0 * crossings - 3.0 * soft_shadow)).clamp(0.0, 1.0)
        group5 = torch.cat([opaque_58_gate, mean_xing_cos, t_at_min, horizon_58], dim=1)

        opaque_58_soft = torch.sigmoid(-c_m / 0.20)

        # Group 6 (10 ch): 1-bounce + 2-bounce bistatic radiosity + Expected-Sionna (+ clean 5.8 residual prior)
        bistatic_feats, exp_58_res_clean = self.bistatic(
            z_m,
            c_m,
            g_par_raw,
            d_3d,
            dr,
            dc,
            d_horiz,
            gy,
            gx,
            itu_415_db,
            opaque_58_gate,
            rv_sq,
            mesh_frac_lit,
            mesh_frac_lit_sig=mesh_frac_lit_sig,
            opaque_58_soft=opaque_58_soft,
        )

        feats = torch.cat([group1, group2, spec_feats, mesh_feats, group5, bistatic_feats], dim=1)

        # Static 5-channel crest summary for 5.8 GHz bifurcated grazing head
        mid_ridge = torch.exp(-((t_at_min - 0.50) / 0.22).square()) * (1.0 - hermite_smoothstep(c_m, 0.35, 1.05))
        c_min_3x3 = -F.max_pool2d(-c_m, kernel_size=3, stride=1, padding=1)
        c_min_3_norm = (c_min_3x3 / 5.0).clamp(-3.0, 3.0)
        c_drop_3_norm = ((c_m - c_min_3x3) / 2.0).clamp(0.0, 3.0)
        crest_static = torch.cat([t_at_min, mid_ridge, horizon_58, c_min_3_norm, c_drop_3_norm], dim=1)

        # Clean 7-channel 5.8 GHz sidecar (all scalar D4-equivariant channels; feats untouched!)
        band58_extra = torch.cat(
            [
                rays["buried_m_norm"],
                rays["chord_att_norm"],
                rays["horizon_58_clean"],
                rays["t_at_min_soft"],
                mesh_frac_lit_sig,
                opaque_58_soft,
                exp_58_res_clean,
            ],
            dim=1,
        )

        # Clean 4-channel 415 MHz sidecar (all scalar D4-equivariant channels; feats & band58_extra untouched!)
        opaque_415_soft = torch.sigmoid(-c_m / 0.35)
        band415_extra = torch.cat(
            [
                rays["horizon_415_clean"],
                rays["t_at_min_soft"],
                mesh_frac_lit_sig,
                opaque_415_soft,
            ],
            dim=1,
        )

        return PhysicsBundle(
            feats=feats,
            prior=prior,
            clearance_m=c_m,
            mesh_frac_lit=mesh_frac_lit,
            crest_static=crest_static,
            band58_extra=band58_extra,
            band415_extra=band415_extra,
            tx_sub_rc=tx_sub,
        )
