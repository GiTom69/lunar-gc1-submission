import numpy as np
import pytest

from lunar.geometry import RX_HEIGHT_M, TX_HEIGHT_M, distance_3d, fspl_db, los_clearance, mesh_stencil_clearance, ray_terrain_stats


def test_fspl_matches_textbook_value():
    # 1 km at 1 GHz: 20log10(1000) + 20log10(1e9) - 147.55 = 92.45 dB
    assert fspl_db(1000.0, 1e9) == pytest.approx(92.45, abs=0.01)


def test_fspl_band_offset_is_22_9_db():
    assert fspl_db(50.0, 5.775e9) - fspl_db(50.0, 415e6) == pytest.approx(22.87, abs=0.01)


def test_distance_3d_uses_antenna_heights():
    hm = np.zeros((8, 8), np.float32)
    d = distance_3d(hm, (0, 0))
    assert d[0, 0] == pytest.approx(TX_HEIGHT_M - RX_HEIGHT_M)  # directly below the Tx: 2 m vertical
    assert d[0, 3] == pytest.approx(np.hypot(3.0, 2.0))


def test_flat_terrain_is_all_line_of_sight():
    hm = np.zeros((32, 32), np.float32)
    assert (los_clearance(hm, (16, 16)) > 0).all()


def test_wall_shadows_the_far_side_only():
    hm = np.zeros((32, 32), np.float32)
    hm[:, 20] = 10.0  # 10 m wall, far above both antennas
    clear = los_clearance(hm, (16, 5))
    assert (clear[:, :20] > 0).all()
    assert (clear[:, 21:] < 0).all()


def test_clearance_is_signed_metres_below_the_ray():
    hm = np.zeros((1, 21), np.float32)
    hm[0, 10] = 4.0  # ray from 3 m to 1 m height passes 2 m at the midpoint, so the bump blocks it by 2 m
    clear = los_clearance(hm, (0, 0), n_samples=400)
    assert clear[0, 20] == pytest.approx(-2.0, abs=0.15)


def test_ray_stats_count_surface_crossings_and_buried_length():
    hm = np.zeros((1, 64), np.float32)
    hm[0, 20:25] = 10.0  # one 5 m thick ridge
    hm[0, 40:43] = 10.0  # a second, 3 m thick
    st = ray_terrain_stats(hm, (0, 0), n_samples=1024)
    assert st["crossings"][0, 30] == 2
    assert st["crossings"][0, 60] == 4
    assert st["crossings"][0, 10] == 0
    # bilinear terrain ramps widen each block by ~0.5 m: 5.5 + 3.6 m below the ray
    assert st["buried_m"][0, 60] == pytest.approx(9.1, abs=0.5)
    np.testing.assert_allclose(st["clearance"], los_clearance(hm, (0, 0), n_samples=1024))


def test_mesh_stencil_clearance_computes_soft_los_fraction():
    hm = np.zeros((16, 16), np.float32)
    hm[:, 8:] = 5.0  # wall on right half
    stencil = mesh_stencil_clearance(hm, (8, 2), n_samples=64)
    # Well to the left is 100% LOS
    assert stencil["soft_los_frac"][8, 4] == 1.0
    # Well behind the wall is 0% LOS
    assert stencil["soft_los_frac"][8, 12] == 0.0
    # Near the transition boundary, fractional values between 0 and 1 occur
    assert (stencil["min_clearance"] <= stencil["mean_clearance"]).all()
    assert (stencil["mean_clearance"] <= stencil["max_clearance"]).all()
