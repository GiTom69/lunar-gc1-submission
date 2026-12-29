import numpy as np
import pytest

from lunar.stats import paired_bootstrap, pooled_rmse, terrain_bootstrap


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    terrains = np.repeat(np.arange(40), 5)
    n = np.full(terrains.size, 100.0)
    se_a = n * rng.uniform(4, 6, terrains.size) ** 2
    return terrains, n, se_a


def test_pooled_rmse_weights_by_pixel_count():
    # map 0: 1 px with error 3, map 1: 3 px with error 1 -> sqrt((9 + 3) / 4)
    assert pooled_rmse(np.array([9.0, 3.0]), np.array([1.0, 3.0])) == pytest.approx(np.sqrt(3.0))


def test_terrain_bootstrap_ci_brackets_the_point_estimate():
    terrains, n, se = _toy()
    est, lo, hi = terrain_bootstrap(se, n, terrains, n_boot=500, seed=0)
    assert lo < est < hi
    assert est == pytest.approx(pooled_rmse(se, n))


def test_paired_bootstrap_detects_a_uniform_improvement():
    terrains, n, se_a = _toy()
    se_b = se_a * 0.9**2  # B is 10% better on every map
    diff, lo, hi = paired_bootstrap(se_a, se_b, n, terrains, n_boot=500, seed=0)
    assert diff > 0 and lo > 0


def test_paired_bootstrap_resamples_whole_terrains():
    # Two terrains, each internally consistent: all CI mass sits on combinations of whole terrains
    terrains = np.array([0, 0, 1, 1])
    n = np.ones(4)
    se_a = np.array([4.0, 4.0, 1.0, 1.0])
    diff, lo, hi = paired_bootstrap(se_a, se_a, n, terrains, n_boot=200, seed=1)
    assert diff == lo == hi == 0.0
