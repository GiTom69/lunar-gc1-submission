import numpy as np

from lunar.splits import assign_terrains


def _terrains():
    multi = [f"m{i:03d}" for i in range(392)]
    single = [f"s{i:04d}" for i in range(5728)]
    return np.array(multi + single), np.array([True] * 392 + [False] * 5728)


def test_assignment_is_deterministic_and_terrain_level():
    t, g = _terrains()
    a = assign_terrains(t, g)
    b = assign_terrains(t[::-1], g[::-1])[::-1]  # order of the index must not matter
    assert (a == b).all()
    assert set(np.unique(a)) == {"fit", "dev", "holdout"}


def test_each_role_is_stratified_by_tx_group():
    t, g = _terrains()
    a = assign_terrains(t, g)
    for role in ("dev", "holdout"):
        assert abs((a[g] == role).sum() - 31) <= 1   # 8% of 392 multi-Tx terrains
        assert abs((a[~g] == role).sum() - 458) <= 1  # 8% of 5728 single-Tx terrains


def test_maps_of_one_terrain_share_a_role():
    t = np.array(["x", "x", "y", "x"])
    g = np.array([True, True, False, True])
    a = assign_terrains(t, g)
    assert a[0] == a[1] == a[3]
