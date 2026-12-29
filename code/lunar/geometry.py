"""Reference (NumPy, CPU) geometry features: 3D distance, free-space loss, line-of-sight clearance.

These are the slow, readable versions used for analysis and as test oracles for the GPU
implementations. Antenna heights follow the simulator (vault/challenge.md, Simulator).
"""

import numpy as np
from scipy.ndimage import map_coordinates

TX_HEIGHT_M = 3.0
RX_HEIGHT_M = 1.0
C_M_PER_S = 299_792_458.0
FREQ_HZ = {"415": 415e6, "58": 5.775e9}


def fspl_db(dist_m, freq_hz):
    """Free-space path loss in dB, isotropic antennas."""
    d = np.maximum(np.asarray(dist_m, dtype=np.float64), 1e-3)
    return 20 * np.log10(d) + 20 * np.log10(freq_hz) + 20 * np.log10(4 * np.pi / C_M_PER_S)


def distance_3d(hm, tx_rc, tx_h=TX_HEIGHT_M, rx_h=RX_HEIGHT_M):
    """Distance (m) from the Tx antenna to the Rx probe above every pixel; 1 m per pixel."""
    hm = np.asarray(hm, dtype=np.float32)
    r, c = np.indices(hm.shape, dtype=np.float32)
    tr, tc = tx_rc
    dz = (hm + rx_h) - (hm[tr, tc] + tx_h)
    return np.sqrt((r - tr) ** 2 + (c - tc) ** 2 + dz**2)


def ray_terrain_stats(hm, tx_rc, tx_h=TX_HEIGHT_M, rx_h=RX_HEIGHT_M, n_samples=256):
    """Profile of the straight Tx->Rx ray against the terrain, per Rx pixel.

    Returns clearance (min height of the ray above ground, m; positive = line of sight),
    crossings (how many times the ray passes through the terrain surface) and buried_m
    (horizontal length of the ray below ground, m). Terrain is sampled bilinearly at
    n_samples interior points, so obstacles thinner than the spacing can be missed.
    """
    hm = np.asarray(hm, dtype=np.float32)
    tr, tc = tx_rc
    z0 = hm[tr, tc] + tx_h
    r, c = np.indices(hm.shape, dtype=np.float32)
    z1 = hm + rx_h
    # Interior points only: the endpoints sit on the antennas, which are above ground by construction
    t = (np.arange(1, n_samples + 1, dtype=np.float32) / (n_samples + 1))[:, None, None]
    rr = tr + t * (r - tr)
    cc = tc + t * (c - tc)
    ground = map_coordinates(hm, [rr.ravel(), cc.ravel()], order=1, mode="nearest").reshape(rr.shape)
    above = (z0 + t * (z1 - z0)) - ground
    under = above < 0
    horiz = np.hypot(r - tr, c - tc)
    return {
        "clearance": above.min(axis=0),
        # Both endpoints are above ground, so every change of side is one surface crossing
        "crossings": np.count_nonzero(under[1:] != under[:-1], axis=0) + under[0] + under[-1],
        "buried_m": under.mean(axis=0) * horiz,
    }


def los_clearance(hm, tx_rc, tx_h=TX_HEIGHT_M, rx_h=RX_HEIGHT_M, n_samples=256):
    """Minimum height (m) of the Tx->Rx ray above the terrain; positive means line of sight."""
    return ray_terrain_stats(hm, tx_rc, tx_h, rx_h, n_samples)["clearance"]


def mesh_stencil_clearance(hm, tx_rc, tx_h=TX_HEIGHT_M, rx_h=RX_HEIGHT_M, n_samples=128):
    """Subpixel triangle stencil clearance and soft LOS fraction (H12).

    Sionna RT places receivers at triangle mesh centroids (+1 m in z) and applies
    scipy griddata interpolation to map back onto regular grid pixels.
    This evaluates rays towards 4 subpixel offsets (r +- 0.35, c +- 0.35)
    and computes:
      - mean_clearance: average clearance over the subpixel stencil (m)
      - min_clearance: minimum clearance across the stencil (m)
      - max_clearance: maximum clearance across the stencil (m)
      - soft_los_frac: fraction of subpixel rays with line-of-sight [0.0 to 1.0]
    """
    hm = np.asarray(hm, dtype=np.float32)
    offsets = [(-0.35, -0.35), (-0.35, 0.35), (0.35, -0.35), (0.35, 0.35)]
    r_base, c_base = np.indices(hm.shape, dtype=np.float32)
    tr, tc = tx_rc
    z0 = hm[tr, tc] + tx_h
    t = (np.arange(1, n_samples + 1, dtype=np.float32) / (n_samples + 1))[:, None, None]

    corner_clearances = []
    for dr_off, dc_off in offsets:
        r = np.clip(r_base + dr_off, 0, hm.shape[0] - 1)
        c = np.clip(c_base + dc_off, 0, hm.shape[1] - 1)
        z1 = map_coordinates(hm, [r.ravel(), c.ravel()], order=1, mode="nearest").reshape(hm.shape) + rx_h
        rr = tr + t * (r - tr)
        cc = tc + t * (c - tc)
        ground = map_coordinates(hm, [rr.ravel(), cc.ravel()], order=1, mode="nearest").reshape(rr.shape)
        above = (z0 + t * (z1 - z0)) - ground
        corner_clearances.append(above.min(axis=0))

    stack = np.stack(corner_clearances, axis=0)
    return {
        "mean_clearance": stack.mean(axis=0),
        "min_clearance": stack.min(axis=0),
        "max_clearance": stack.max(axis=0),
        "soft_los_frac": (stack >= 0.0).mean(axis=0).astype(np.float32),
    }
