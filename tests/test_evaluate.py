import numpy as np
import pytest

from scorecard.evaluate import bootstrap_range, calibration_table


def test_calibration_table_matches_hand_example():
    # Sorted by prediction: 0.1 (repaid), 0.2 (defaulted) | 0.6 (repaid), 0.8 (defaulted)
    table = calibration_table(
        defaulted=[0, 1, 1, 0], predicted_pd=[0.1, 0.2, 0.8, 0.6], groups=2
    )
    assert list(table["borrowers"]) == [2, 2]
    assert list(table["mean_predicted"]) == pytest.approx([0.15, 0.70])
    assert list(table["actual_rate"]) == pytest.approx([0.5, 0.5])


def test_calibration_groups_are_equal_sized():
    rng = np.random.default_rng(0)  # made-up numbers, only to check group sizes
    table = calibration_table(rng.integers(0, 2, 1000), rng.random(1000), groups=10)
    assert list(table["borrowers"]) == [100] * 10
    assert table["mean_predicted"].is_monotonic_increasing


def test_bootstrap_range_of_a_constant_is_that_constant():
    low, high = bootstrap_range(lambda rows: 7.0, n_rows=50, rounds=20)
    assert (low, high) == (7.0, 7.0)


def test_bootstrap_range_brackets_the_sample_mean_and_reproduces():
    values = np.arange(100.0)  # mean 49.5

    def mean_of(rows):
        return values[rows].mean()

    low, high = bootstrap_range(mean_of, n_rows=100, rounds=300, seed=1)
    assert low < 49.5 < high
    assert high - low < 20  # standard error is about 2.9, so the range is about 11 wide
    assert (low, high) == bootstrap_range(mean_of, n_rows=100, rounds=300, seed=1)
