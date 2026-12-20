import numpy as np
import pandas as pd
import pytest

from scorecard.binning import (
    BINS,
    assign_bins,
    bin_features,
    bin_summary,
    coefficient_table,
    one_hot,
)


def test_assign_bins_matches_hand_example():
    # Edges 0, 1, 2 mean: exactly 0 (or anything below 1), 1, and 2 or more.
    values = pd.Series([0, 0.5, 1, 2, 7, np.nan])
    result = assign_bins(values, [0, 1, 2], ["0", "1", "2+"], missing="unknown")
    assert list(result) == ["0", "0", "1", "2+", "2+", "unknown"]


def test_a_value_on_an_edge_goes_into_the_bin_that_starts_there():
    values = pd.Series([0.0999, 0.1, 0.9, 1.0, 50.0])
    spec = BINS["RevolvingUtilizationOfUnsecuredLines"]
    result = assign_bins(values, spec["edges"], spec["labels"])
    assert list(result) == ["under 10%", "10-30%", "90-100%", "100% or more", "100% or more"]


def test_assign_bins_keeps_every_label_as_a_category_even_if_unused():
    result = assign_bins(pd.Series([0, 0]), [0, 1, 2], ["0", "1", "2+"], missing="unknown")
    assert list(result.cat.categories) == ["0", "1", "2+", "unknown"]


def test_assign_bins_rejects_bad_input():
    with pytest.raises(ValueError):  # value below the lowest edge
        assign_bins(pd.Series([17]), [18, 30], ["18-29", "30+"])
    with pytest.raises(ValueError):  # missing value but no label for it
        assign_bins(pd.Series([np.nan, 20]), [18, 30], ["18-29", "30+"])
    with pytest.raises(ValueError):  # two edges, one label
        assign_bins(pd.Series([20]), [18, 30], ["18-29"])
    with pytest.raises(ValueError):  # edges out of order
        assign_bins(pd.Series([20]), [30, 18], ["a", "b"])


def test_every_bin_definition_has_one_label_per_edge():
    for feature, spec in BINS.items():
        assert len(spec["edges"]) == len(spec["labels"]), feature
        assert spec["edges"] == sorted(spec["edges"]), feature


def test_one_hot_leaves_out_the_first_bin_as_the_reference():
    binned = pd.DataFrame(
        {"late": assign_bins(pd.Series([0, 1, 5]), [0, 1, 2], ["0", "1", "2+"])}
    )
    table = one_hot(binned)
    assert list(table.columns) == ["late: 1", "late: 2+"]
    # Row by row: reference bin is all zeros, then one 1 in the right column.
    assert table.to_numpy().tolist() == [[0, 0], [1, 0], [0, 1]]


def test_one_hot_columns_do_not_depend_on_which_bins_appear():
    spec = dict(edges=[0, 1, 2], labels=["0", "1", "2+"], missing="unknown")
    only_zeros = pd.DataFrame({"late": assign_bins(pd.Series([0, 0]), **spec)})
    mixed = pd.DataFrame({"late": assign_bins(pd.Series([3, np.nan]), **spec)})
    assert list(one_hot(only_zeros).columns) == list(one_hot(mixed).columns)


def test_bin_features_bins_each_configured_column():
    bins = {"late": dict(edges=[0, 1], labels=["0", "1+"], missing=None)}
    data = pd.DataFrame({"late": [0, 3], "ignored": [9, 9]})
    binned = bin_features(data, bins)
    assert list(binned.columns) == ["late"]
    assert list(binned["late"]) == ["0", "1+"]


def test_bin_summary_matches_hand_count():
    # Bin "0": four borrowers, one default. Bin "1+": two borrowers, both default.
    labels = assign_bins(pd.Series([0, 0, 0, 0, 1, 4]), [0, 1], ["0", "1+"])
    defaulted = pd.Series([0, 0, 1, 0, 1, 1])
    table = bin_summary(labels, defaulted)
    assert table.loc["0", "borrowers"] == 4
    assert table.loc["0", "defaults"] == 1
    assert table.loc["0", "default_rate"] == pytest.approx(0.25)
    assert table.loc["1+", "default_rate"] == pytest.approx(1.0)


def test_coefficient_table_turns_log_odds_into_odds_ratios():
    table = coefficient_table([np.log(2), 0.0], ["age: 30-39", "age: 40-49"])
    assert list(table["feature"]) == ["Age", "Age"]
    assert list(table["bin"]) == ["30-39", "40-49"]
    assert list(table["odds_ratio"]) == pytest.approx([2.0, 1.0])
