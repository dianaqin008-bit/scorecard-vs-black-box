"""Checks on a model's predicted probabilities of default (PD)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calibration_table(defaulted, predicted_pd, groups: int = 10) -> pd.DataFrame:
    """Compare predicted and actual default rates in equal-sized groups.

    Sort the borrowers by predicted PD and cut them into `groups` groups of
    (nearly) equal size. In each group, compare the average predicted PD with
    the share that actually defaulted. A well-calibrated model has the two
    close together: of the people it gives a 10% PD, about 10% default.

    Calibration matters here because the approval cutoff is a PD. If the model
    says 10% and the truth is 20%, the cutoff approves loans that lose money.
    """
    table = pd.DataFrame(
        {"predicted": np.asarray(predicted_pd), "defaulted": np.asarray(defaulted)}
    ).sort_values("predicted", kind="stable")
    # Group number 0..groups-1 by position in the sorted order.
    table["group"] = np.arange(len(table)) * groups // len(table)
    return (
        table.groupby("group")
        .agg(
            borrowers=("defaulted", "count"),
            mean_predicted=("predicted", "mean"),
            actual_rate=("defaulted", "mean"),
        )
        .reset_index()
    )


def bootstrap_range(statistic, n_rows: int, rounds: int = 500, seed: int = 0):
    """A rough 95% range for a number computed from a sample of `n_rows` rows.

    The test set is one sample of borrowers. A different sample would give a
    slightly different answer. The bootstrap imitates that: draw `n_rows` row
    numbers with replacement (some rows twice, some not at all), recompute the
    number, and repeat. The middle 95% of the results is the range.

    `statistic` is any function that takes an array of row numbers and returns
    one number, for example the AUC gap between two models on those rows.
    Returns (low end, high end).
    """
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(rounds):
        rows = rng.integers(0, n_rows, size=n_rows)
        results.append(statistic(rows))
    low, high = np.percentile(results, [2.5, 97.5])
    return float(low), float(high)
