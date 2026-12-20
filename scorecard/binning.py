"""Turn raw numbers into a few named groups ("bins") for the explainable model.

Why bin at all? A logistic regression on the raw number assumes each extra
unit changes the risk by the same amount. Credit risk does not work that way:
going from 0 to 1 late payment matters far more than going from 5 to 6. With
bins, every group gets its own coefficient, and a credit officer can read the
model as a table: "utilisation 90-100%: this much riskier than under 10%".

The bin edges below are fixed, round numbers chosen before looking at the test
data. They are not learned from the data, so they cannot leak.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# One entry per feature used by the explainable model.
#   edges:   the lower bound of each bin. A value falls in the last bin whose
#            edge it has reached, so edges [0, 1, 2] mean 0, 1, and 2-or-more.
#   labels:  one name per bin. The FIRST label is the reference group that the
#            model's coefficients are measured against.
#   missing: the name for the missing-value bin, or None if missing values are
#            not expected (then a missing value raises an error).
BINS = {
    "RevolvingUtilizationOfUnsecuredLines": {
        "edges": [0, 0.1, 0.3, 0.6, 0.9, 1.0],
        "labels": ["under 10%", "10-30%", "30-60%", "60-90%", "90-100%", "100% or more"],
        "missing": None,
    },
    "age": {
        "edges": [18, 30, 40, 50, 60, 70],
        "labels": ["18-29", "30-39", "40-49", "50-59", "60-69", "70+"],
        "missing": None,
    },
    "NumberOfTime30-59DaysPastDueNotWorse": {
        "edges": [0, 1, 2],
        "labels": ["0", "1", "2+"],
        "missing": "code 96/98",
    },
    "NumberOfTime60-89DaysPastDueNotWorse": {
        "edges": [0, 1],
        "labels": ["0", "1+"],
        "missing": "code 96/98",
    },
    "NumberOfTimes90DaysLate": {
        "edges": [0, 1, 2],
        "labels": ["0", "1", "2+"],
        "missing": "code 96/98",
    },
    "MonthlyIncome": {
        "edges": [0, 2500, 5000, 7500, 10000],
        "labels": ["under 2,500", "2,500-4,999", "5,000-7,499", "7,500-9,999", "10,000+"],
        "missing": "not reported",
    },
}

# Shorter names for tables and charts.
SHORT_NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "Card utilisation",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "Times 30-59 days late",
    "NumberOfTime60-89DaysPastDueNotWorse": "Times 60-89 days late",
    "NumberOfTimes90DaysLate": "Times 90+ days late",
    "MonthlyIncome": "Monthly income",
}


def assign_bins(
    values: pd.Series, edges: list[float], labels: list[str], missing: str | None = None
) -> pd.Series:
    """Give each value the label of its bin.

    A value belongs to the last bin whose lower edge it has reached. With
    edges [0, 1, 2] and labels ["0", "1", "2+"], the value 1 gets "1" and the
    value 7 gets "2+". Missing values get the `missing` label.
    """
    if len(edges) != len(labels):
        raise ValueError("need exactly one label per edge")
    if list(edges) != sorted(set(edges)):
        raise ValueError("edges must be increasing with no repeats")
    if (values < edges[0]).any():
        raise ValueError(f"found a value below the lowest edge {edges[0]}")
    if values.isna().any() and missing is None:
        raise ValueError("found missing values but no `missing` label was given")

    # Position of each value among the edges: 0 means the first bin, and so on.
    position = np.searchsorted(edges, values.fillna(edges[0]), side="right") - 1
    names = np.array(labels, dtype=object)[position]
    names[values.isna().to_numpy()] = missing

    categories = list(labels) + ([missing] if missing is not None else [])
    return pd.Series(
        pd.Categorical(names, categories=categories), index=values.index, name=values.name
    )


def bin_features(data: pd.DataFrame, bins: dict = BINS) -> pd.DataFrame:
    """Bin every feature listed in `bins`. One text column per feature."""
    binned = {}
    for feature, spec in bins.items():
        binned[feature] = assign_bins(
            data[feature], spec["edges"], spec["labels"], spec["missing"]
        )
    return pd.DataFrame(binned, index=data.index)


def one_hot(binned: pd.DataFrame) -> pd.DataFrame:
    """Turn binned columns into 0/1 columns, one per bin, named "feature: bin".

    The first bin of each feature is left out. It becomes the reference group:
    a borrower who is in the first bin of every feature has all zeros, and
    every coefficient is read as "compared with the first bin".

    The columns depend only on the bin definitions, never on which bins happen
    to appear in the data, so train and test always get the same columns.
    """
    columns = {}
    for feature in binned.columns:
        categories = list(binned[feature].cat.categories)
        for label in categories[1:]:
            columns[f"{feature}: {label}"] = (binned[feature] == label).astype(int)
    return pd.DataFrame(columns, index=binned.index)


def bin_summary(bin_labels: pd.Series, defaulted: pd.Series) -> pd.DataFrame:
    """Borrowers, defaults and default rate in each bin of one feature.

    This is the table a credit analyst looks at before fitting anything: does
    the default rate move across the bins the way common sense says it should?
    """
    table = (
        pd.DataFrame({"bin": bin_labels, "defaulted": defaulted})
        .groupby("bin", observed=False)["defaulted"]
        .agg(borrowers="count", defaults="sum")
    )
    table["default_rate"] = table["defaults"] / table["borrowers"]
    return table


def coefficient_table(coefficients, column_names, short_names: dict = SHORT_NAMES) -> pd.DataFrame:
    """Line up a fitted logistic regression's coefficients with their bins.

    `coefficients` are the model's numbers in the same order as `column_names`
    (the columns made by `one_hot`).

    A coefficient is a change in the log-odds of default compared with the
    feature's reference bin. Log-odds are hard to picture, so the table also
    shows the odds ratio, exp(coefficient): an odds ratio of 3 means the odds
    of default are three times those of the reference bin, with every other
    feature held the same.
    """
    rows = []
    for name, value in zip(column_names, coefficients):
        feature, label = name.split(": ", 1)
        rows.append(
            {
                "feature": short_names.get(feature, feature),
                "bin": label,
                "coefficient": value,
                "odds_ratio": np.exp(value),
            }
        )
    return pd.DataFrame(rows)


# TODO(you): stretch goal 1, a points-based scorecard. It belongs in this file.
#   1. weight_of_evidence(bin_labels, defaulted): for each bin,
#        WoE = ln( share of all good borrowers in the bin
#                  / share of all bad borrowers in the bin )
#      `bin_summary` above already gives you the counts you need.
#   2. Replace each bin label with its WoE and fit the logistic regression on
#      those numbers (one coefficient per feature instead of one per bin).
#   3. Scale to points: choose "points to double the odds" (PDO, often 20), a
#      base score (often 600) and the odds at that score (often 50 to 1).
#        factor = PDO / ln(2)
#        offset = base_score - factor * ln(base_odds)
#        score  = offset + factor * ln(odds of being good)
#      Then every bin of every feature is worth a whole number of points, and a
#      declined applicant can be told which bins cost them the most points.
