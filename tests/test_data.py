import numpy as np
import pandas as pd
import pytest

from scorecard.data import (
    FEATURES,
    PAST_DUE_COLUMNS,
    TARGET,
    check_raw,
    clean,
    split_train_valid_test,
)


def synthetic_rows(n_rows: int, n_defaults: int) -> pd.DataFrame:
    """SYNTHETIC data with the real column names. Used only to test the plumbing."""
    data = pd.DataFrame({name: np.zeros(n_rows) for name in FEATURES})
    data["age"] = 40
    data[TARGET] = [1] * n_defaults + [0] * (n_rows - n_defaults)
    return data


def test_clean_replaces_codes_and_drops_minors():
    data = synthetic_rows(4, 1)
    data.loc[0, PAST_DUE_COLUMNS] = 98
    data.loc[1, PAST_DUE_COLUMNS] = 96
    data.loc[2, PAST_DUE_COLUMNS] = 3
    data.loc[3, "age"] = 0

    cleaned = clean(data)

    assert len(cleaned) == 3  # the age-0 row is gone
    for column in PAST_DUE_COLUMNS:
        assert cleaned[column].isna().tolist() == [True, True, False]
        assert cleaned[column].iloc[2] == 3  # a real count is untouched
    assert data.loc[0, PAST_DUE_COLUMNS[0]] == 98  # the input is not modified


def test_split_is_60_20_20_stratified_and_does_not_overlap():
    data = synthetic_rows(100, 10)
    train, valid, test = split_train_valid_test(data, seed=0)

    assert (len(train), len(valid), len(test)) == (60, 20, 20)
    # Stratified: each piece keeps the 10% default rate exactly.
    assert (train[TARGET].sum(), valid[TARGET].sum(), test[TARGET].sum()) == (6, 2, 2)
    all_rows = list(train.index) + list(valid.index) + list(test.index)
    assert sorted(all_rows) == list(range(100))  # every row used exactly once


def test_split_reproduces_with_the_same_seed():
    data = synthetic_rows(100, 10)
    first = split_train_valid_test(data, seed=0)
    second = split_train_valid_test(data, seed=0)
    assert list(first[2].index) == list(second[2].index)


def test_check_raw_rejects_the_wrong_file():
    with pytest.raises(ValueError):  # right columns, wrong number of rows
        check_raw(synthetic_rows(100, 10))
    with pytest.raises(ValueError):  # a column is missing
        check_raw(synthetic_rows(100, 10).drop(columns="age"))
