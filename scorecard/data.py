"""Load, check, clean and split the "Give Me Some Credit" data.

The data is the training file of a 2011 Kaggle competition. Each row is one
borrower. The target, `SeriousDlqin2yrs`, is 1 if the borrower went 90 days or
more past due in the two years after the snapshot, and 0 otherwise.

We read it from OpenML, which hosts a copy that needs no login:
https://www.openml.org/d/45577
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

OPENML_DATA_ID = 45577
EXPECTED_ROWS = 150_000

TARGET = "SeriousDlqin2yrs"
FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

# The three "how many times past due" columns contain 96 and 98. Nobody was
# late 98 times in two years: these are codes from the credit bureau file, not
# counts. We turn them into missing values so no model reads them as numbers.
PAST_DUE_COLUMNS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
PAST_DUE_CODES = [96, 98]

MINIMUM_AGE = 18  # one row has age 0; a lender cannot lend to a minor


def load_raw(cache_dir: str | Path) -> pd.DataFrame:
    """Download the dataset from OpenML, or read it from `cache_dir` if it is there.

    The first call downloads about 3 MB. Later calls read the cached copy and
    make no network request.
    """
    from sklearn.datasets import fetch_openml  # imported here so tests need no network

    bunch = fetch_openml(
        data_id=OPENML_DATA_ID, as_frame=True, data_home=str(cache_dir), parser="auto"
    )
    data = bunch.frame.copy()
    data[TARGET] = data[TARGET].astype(int)  # OpenML stores the 0/1 target as text
    return data


def check_raw(data: pd.DataFrame) -> None:
    """Stop with a clear error if this is not the dataset we think it is."""
    missing = [name for name in [TARGET] + FEATURES if name not in data.columns]
    if missing:
        raise ValueError(f"columns missing from the data: {missing}")
    if len(data) != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS:,} rows, found {len(data):,}")
    if set(data[TARGET].unique()) != {0, 1}:
        raise ValueError("the target should contain only 0 and 1")


def split_train_valid_test(
    data: pd.DataFrame, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the rows 60% / 20% / 20% into train, validation and test.

    - train: the models learn from these rows.
    - validation: we choose the approval cutoff on these rows.
    - test: only used to report results, never to make a choice.

    The split is stratified, which means each piece keeps the same share of
    defaults as the whole file. With only about 7% defaults, a plain random
    split could give one piece noticeably more or fewer by chance.
    """
    train, rest = train_test_split(
        data, test_size=0.4, stratify=data[TARGET], random_state=seed
    )
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return train, valid, test


def clean(data: pd.DataFrame) -> pd.DataFrame:
    """Apply fixed cleaning rules. Nothing here is learned from the data.

    Because the rules are fixed in advance (they do not depend on averages or
    anything else computed from the rows), applying them to the test set does
    not leak information.

    1. Drop rows with an age under 18.
    2. Replace the codes 96 and 98 in the past-due counts with missing values.
    """
    cleaned = data[data["age"] >= MINIMUM_AGE].copy()
    for column in PAST_DUE_COLUMNS:
        is_code = cleaned[column].isin(PAST_DUE_CODES)
        cleaned[column] = cleaned[column].astype(float).mask(is_code, np.nan)
    return cleaned
