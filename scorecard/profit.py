"""From a predicted probability of default to an approval decision and a profit.

A model gives each applicant a probability of default (PD). The lender picks
a cutoff and approves everyone whose PD is at or below it. Three things can
then happen to an applicant:

- approved and repays:   the lender earns `profit_good`
- approved and defaults: the lender loses `loss_bad`
- declined:              nothing is earned and nothing is lost

All dollar figures are per loan. `loss_bad` is entered as a positive number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def break_even_pd(profit_good: float, loss_bad: float) -> float:
    """The PD at which a loan is expected to earn exactly zero.

    Expected profit of one loan = (1 - PD) * profit_good - PD * loss_bad.
    Setting that to zero gives PD = profit_good / (profit_good + loss_bad).
    If the model's probabilities are accurate, this is the best cutoff:
    every loan below it is expected to make money, every loan above it to lose.
    """
    if profit_good <= 0 or loss_bad <= 0:
        raise ValueError("profit_good and loss_bad must both be positive")
    return profit_good / (profit_good + loss_bad)


def profit_at_cutoff(
    defaulted, predicted_pd, cutoff: float, profit_good: float, loss_bad: float
) -> dict:
    """Outcome of approving every applicant with predicted PD <= cutoff.

    `defaulted` holds what actually happened (1 = defaulted, 0 = repaid).
    Profit is reported per applicant (approved or not), so the number does not
    depend on how many rows are in the sample.
    """
    defaulted = np.asarray(defaulted)
    predicted_pd = np.asarray(predicted_pd)
    if len(defaulted) != len(predicted_pd):
        raise ValueError("defaulted and predicted_pd must have the same length")

    approved = predicted_pd <= cutoff
    bad_approved = int(defaulted[approved].sum())
    good_approved = int(approved.sum()) - bad_approved
    total_profit = good_approved * profit_good - bad_approved * loss_bad
    return {
        "cutoff": cutoff,
        "approval_rate": approved.mean(),
        "good_approved": good_approved,
        "bad_approved": bad_approved,
        "profit_per_applicant": total_profit / len(defaulted),
    }


def profit_curve(
    defaulted, predicted_pd, cutoffs, profit_good: float, loss_bad: float
) -> pd.DataFrame:
    """One row per cutoff: approval rate, loans approved, profit per applicant."""
    rows = [
        profit_at_cutoff(defaulted, predicted_pd, cutoff, profit_good, loss_bad)
        for cutoff in cutoffs
    ]
    return pd.DataFrame(rows)


def best_cutoff(curve: pd.DataFrame) -> pd.Series:
    """The row of a profit curve with the highest profit per applicant.

    If two cutoffs tie, the lower (stricter) one is returned.
    """
    return curve.loc[curve["profit_per_applicant"].idxmax()]
