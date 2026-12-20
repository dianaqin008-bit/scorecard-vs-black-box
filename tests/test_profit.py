import pytest

from scorecard.profit import best_cutoff, break_even_pd, profit_at_cutoff, profit_curve

# Five made-up applicants, small enough to work out by hand.
# Sorted by predicted PD: 0.05 good, 0.10 good, 0.20 BAD, 0.30 good, 0.60 BAD.
DEFAULTED = [0, 0, 0, 1, 1]
PREDICTED_PD = [0.05, 0.10, 0.30, 0.20, 0.60]
PROFIT_GOOD, LOSS_BAD = 1000, 5000


def test_break_even_pd_is_profit_over_profit_plus_loss():
    # (1 - p) * 1000 = p * 5000  ->  p = 1/6
    assert break_even_pd(1000, 5000) == pytest.approx(1 / 6)
    assert break_even_pd(1000, 1000) == pytest.approx(0.5)


def test_break_even_pd_rejects_non_positive_inputs():
    with pytest.raises(ValueError):
        break_even_pd(0, 5000)
    with pytest.raises(ValueError):
        break_even_pd(1000, -5000)


def test_profit_at_cutoff_matches_hand_calculation():
    # Cutoff 0.25 approves PDs 0.05, 0.10 and 0.20: two good loans, one bad.
    # Profit = 2 * 1000 - 1 * 5000 = -3000, over 5 applicants = -600 each.
    result = profit_at_cutoff(DEFAULTED, PREDICTED_PD, 0.25, PROFIT_GOOD, LOSS_BAD)
    assert result["good_approved"] == 2
    assert result["bad_approved"] == 1
    assert result["approval_rate"] == pytest.approx(0.6)
    assert result["profit_per_applicant"] == pytest.approx(-600)


def test_cutoff_is_inclusive():
    # A PD exactly equal to the cutoff is approved: 0.05 and 0.10 get through.
    result = profit_at_cutoff(DEFAULTED, PREDICTED_PD, 0.10, PROFIT_GOOD, LOSS_BAD)
    assert result["good_approved"] == 2
    assert result["bad_approved"] == 0
    assert result["profit_per_applicant"] == pytest.approx(400)


def test_approving_nobody_earns_nothing_and_approving_everyone_is_the_base_case():
    nobody = profit_at_cutoff(DEFAULTED, PREDICTED_PD, 0.0, PROFIT_GOOD, LOSS_BAD)
    assert nobody["approval_rate"] == 0
    assert nobody["profit_per_applicant"] == 0

    # Everyone: 3 good, 2 bad -> 3000 - 10000 = -7000 -> -1400 each.
    everyone = profit_at_cutoff(DEFAULTED, PREDICTED_PD, 1.0, PROFIT_GOOD, LOSS_BAD)
    assert everyone["approval_rate"] == 1
    assert everyone["profit_per_applicant"] == pytest.approx(-1400)


def test_profit_curve_and_best_cutoff():
    cutoffs = [0.0, 0.05, 0.10, 0.25, 0.40, 1.0]
    curve = profit_curve(DEFAULTED, PREDICTED_PD, cutoffs, PROFIT_GOOD, LOSS_BAD)
    # By hand: 0, 200, 400, -600, -400, -1400 per applicant.
    assert list(curve["profit_per_applicant"]) == pytest.approx([0, 200, 400, -600, -400, -1400])

    best = best_cutoff(curve)
    assert best["cutoff"] == pytest.approx(0.10)
    assert best["profit_per_applicant"] == pytest.approx(400)


def test_best_cutoff_prefers_the_stricter_cutoff_on_a_tie():
    # Cutoffs 0.10 and 0.15 approve the same two applicants.
    curve = profit_curve(DEFAULTED, PREDICTED_PD, [0.10, 0.15], PROFIT_GOOD, LOSS_BAD)
    assert best_cutoff(curve)["cutoff"] == pytest.approx(0.10)


def test_a_bigger_loss_never_raises_profit():
    small = profit_at_cutoff(DEFAULTED, PREDICTED_PD, 0.25, PROFIT_GOOD, 2500)
    large = profit_at_cutoff(DEFAULTED, PREDICTED_PD, 0.25, PROFIT_GOOD, 10000)
    assert large["profit_per_applicant"] < small["profit_per_applicant"]


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        profit_at_cutoff([0, 1], [0.1], 0.5, PROFIT_GOOD, LOSS_BAD)
