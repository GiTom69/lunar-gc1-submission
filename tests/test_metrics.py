import numpy as np
import pytest

from lunar.metrics import PLACEHOLDER_DB, combined_score, masked_rmse, per_map_rmse


def test_masked_rmse_ignores_invalid_pixels():
    target = np.array([[100.0, PLACEHOLDER_DB], [110.0, 120.0]])
    pred = np.array([[101.0, 0.0], [109.0, 120.0]])  # huge error only on the masked-out pixel
    mask = np.array([[1, 0], [1, 1]])
    # valid errors: 1, -1, 0 -> RMSE = sqrt(2/3)
    assert masked_rmse(pred, target, mask) == pytest.approx(np.sqrt(2 / 3))


def test_masked_rmse_pools_over_batch():
    target = np.zeros((2, 2, 2))
    pred = np.zeros((2, 2, 2))
    pred[0] = 2.0  # map 0: 4 pixels with error 2; map 1: perfect
    mask = np.ones((2, 2, 2))
    assert masked_rmse(pred, target, mask) == pytest.approx(np.sqrt(16 / 8))


def test_per_map_rmse_returns_one_value_per_map():
    target = np.zeros((2, 2, 2))
    pred = np.zeros((2, 2, 2))
    pred[0] = 2.0
    mask = np.ones((2, 2, 2))
    np.testing.assert_allclose(per_map_rmse(pred, target, mask), [2.0, 0.0])


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        masked_rmse(np.zeros((2, 2)), np.zeros((2, 3)), np.ones((2, 2)))


def test_empty_mask_raises():
    with pytest.raises(ValueError):
        masked_rmse(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)))


def test_combined_score_reproduces_baseline_table():
    # Organizers' two-model baseline: 4.66 / 6.28 dB -> 5.47 combined
    assert combined_score(4.66, 6.28) == pytest.approx(5.47)
