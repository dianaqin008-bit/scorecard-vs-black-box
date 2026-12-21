# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Scorecard vs Black Box
#
# **The question.** A bank has to be able to tell a declined applicant why they
# were declined. That is easy with a simple model that reads like a table, and
# hard with a "black box" such as gradient boosting. So:
#
# 1. How much predictive power do we give up by using the simple model?
# 2. Which approval cutoff makes the most money, and does the answer change
#    between the two models?
#
# The notebook ends in an approval cutoff and a dollar figure, not an accuracy
# score.
#
# **How to read this notebook.** Each step has a short explanation, then code,
# then the output. The reusable logic lives in the `scorecard/` package next to
# this notebook; the notebook only calls it.

# %%
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

# The notebook lives in notebooks/, the package one level up.
PROJECT = Path.cwd() if (Path.cwd() / "scorecard").exists() else Path.cwd().parent
sys.path.insert(0, str(PROJECT))

from scorecard import charts
from scorecard.binning import BINS, SHORT_NAMES, bin_features, bin_summary, coefficient_table, one_hot
from scorecard.data import FEATURES, PAST_DUE_CODES, PAST_DUE_COLUMNS, TARGET, check_raw, clean, load_raw, split_train_valid_test
from scorecard.evaluate import bootstrap_range, calibration_table
from scorecard.profit import best_cutoff, break_even_pd, profit_at_cutoff, profit_curve

SEED = 0  # every random step uses this, so the numbers reproduce
FIGURES = PROJECT / "figures"
pd.set_option("display.precision", 4)

# %% [markdown]
# ## 1. The data
#
# "Give Me Some Credit" is the training file of a 2011 Kaggle competition:
# 150,000 borrowers, ten facts about each, and whether they went 90 days or
# more past due in the following two years. I will call that outcome a
# **default**. The copy used here is hosted by OpenML (dataset 45577), which
# needs no login. The first run downloads about 3 MB into `data/raw/`; later
# runs read the saved copy.
#
# `check_raw` stops the notebook if the file is not what we expect (150,000
# rows, the known column names, a 0/1 target).

# %%
raw = load_raw(PROJECT / "data" / "raw")
check_raw(raw)

print(f"{len(raw):,} borrowers, {len(FEATURES)} features")
print(f"{raw[TARGET].sum():,} defaulted, which is {raw[TARGET].mean():.2%} of them")
raw.head()

# %% [markdown]
# ## 2. Split first, look later
#
# A model can always look good on the rows it learned from, in the same way a
# student can score 100% on a test they have already seen the answers to. The
# only honest score is on rows the model has never seen. So before doing
# anything else, the rows are split into three piles:
#
# | Pile | Share | Used for |
# |---|---|---|
# | train | 60% | the models learn from these rows |
# | validation | 20% | choosing the approval cutoff |
# | test | 20% | reporting results, never for making a choice |
#
# The split is **stratified**: each pile keeps the same share of defaults.
#
# **Data leakage** is when information the model should not have sneaks into
# training. Two kinds matter here:
#
# - *Leakage from the test rows.* If we compute anything from all the rows (an
#   average to fill gaps, the bin edges, which features to keep) and then
#   "test" on some of those same rows, the test is no longer unseen. That is
#   why the split comes first and why everything below is fitted on train only.
# - *Leakage from the future.* A feature that is only known after the loan
#   went bad (for example "sent to collections") predicts perfectly in the data
#   and is useless at the moment of the application. Section 3 checks for this.

# %%
train_raw, valid_raw, test_raw = split_train_valid_test(raw, seed=SEED)

for name, pile in [("train", train_raw), ("validation", valid_raw), ("test", test_raw)]:
    print(f"{name:<11}{len(pile):>8,} rows   default rate {pile[TARGET].mean():.2%}")

# %% [markdown]
# ## 3. What is in the features (training rows only)
#
# The table below is the competition's data dictionary in my own words, with a
# judgement on whether a lender would know each fact on the day of the
# application.

# %%
dictionary = pd.DataFrame(
    [
        ("RevolvingUtilizationOfUnsecuredLines", "Card and credit-line balances divided by their limits", "Yes, from the credit bureau"),
        ("age", "Age in years", "Yes"),
        ("NumberOfTime30-59DaysPastDueNotWorse", "Times 30-59 days late in the last 2 years", "Yes, past behaviour"),
        ("NumberOfTime60-89DaysPastDueNotWorse", "Times 60-89 days late in the last 2 years", "Yes, past behaviour"),
        ("NumberOfTimes90DaysLate", "Times 90 or more days late (no time window is stated)", "Probably: see the check below"),
        ("DebtRatio", "Monthly debt payments and living costs divided by monthly income", "Yes, from the application"),
        ("MonthlyIncome", "Monthly income", "Yes, from the application"),
        ("NumberOfOpenCreditLinesAndLoans", "Open loans and credit lines", "Yes, from the credit bureau"),
        ("NumberRealEstateLoansOrLines", "Mortgages and home-equity lines", "Yes, from the credit bureau"),
        ("NumberOfDependents", "Dependents, not counting the borrower", "Yes, from the application"),
    ],
    columns=["feature", "meaning", "known at application?"],
)
with pd.option_context("display.max_colwidth", None):
    display(dictionary)

# %% [markdown]
# **A leakage check on the numbers.** `NumberOfTimes90DaysLate` deserves a
# second look, because the target is also "90 days late", just in the *next*
# two years. If the feature were secretly counting the same event as the
# target, it would predict almost perfectly on its own. A quick way to check
# every feature is its **AUC** when used alone (AUC is explained in section 6:
# 0.5 is a coin flip, 1.0 is perfect).

# %%
def single_feature_auc(values: pd.Series, defaulted: pd.Series) -> float:
    """AUC from ranking borrowers by one feature (missing values treated as lowest)."""
    auc = roc_auc_score(defaulted, values.fillna(values.min() - 1))
    return max(auc, 1 - auc)  # a feature that ranks backwards is just as informative


alone = pd.Series(
    {feature: single_feature_auc(train_raw[feature], train_raw[TARGET]) for feature in FEATURES},
    name="AUC on its own",
).sort_values(ascending=False)
display(alone.to_frame())

defaulters = train_raw[train_raw[TARGET] == 1]
never_90_late = (defaulters["NumberOfTimes90DaysLate"] == 0).mean()
print(f"{never_90_late:.0%} of training defaulters had never been 90 days late before.")

# %% [markdown]
# No feature is anywhere near perfect on its own, and most defaulters had a
# zero in `NumberOfTimes90DaysLate`, so that column is not a copy of the
# target. I cannot prove from the file alone when each number was measured;
# the data dictionary says they describe the past, and the numbers are
# consistent with that.
#
# ### Odd values
#
# Still looking only at the training rows:

# %%
print("Missing values (share of training rows):")
missing = train_raw[FEATURES].isna().mean()
print(missing[missing > 0].map("{:.1%}".format).to_string())

print("\nLargest values in the past-due counts:")
for column in PAST_DUE_COLUMNS:
    counts = train_raw[column].value_counts().sort_index().tail(3)
    print(f"  {column}: " + ", ".join(f"{value} in {count:,} rows" for value, count in counts.items()))

has_code = train_raw[PAST_DUE_COLUMNS].isin(PAST_DUE_CODES).any(axis=1)
print(f"\nRows with a 96 or 98 code: {has_code.sum()}, default rate {train_raw.loc[has_code, TARGET].mean():.0%}")
print(f"Rows with age under 18: {(train_raw['age'] < 18).sum()}")
print(f"Rows with card utilisation above 100%: {(train_raw['RevolvingUtilizationOfUnsecuredLines'] > 1).sum():,}")
print(f"Exact duplicate rows: {train_raw.duplicated().sum()}")

# %% [markdown]
# What to do about each:
#
# - **96 and 98 in the past-due counts.** The counts run 0, 1, 2 ... up to the
#   low teens, then jump to 96 and 98. Those are codes, not counts (the source
#   does not say what they mean). The same rows carry the code in all three
#   columns. `clean` turns them into missing values, and each model then gets
#   to treat "has the code" as its own group.
# - **Age 0.** One borrower in the whole file. `clean` drops rows under 18.
# - **Missing income and dependents.** Left as missing. The scorecard gives
#   "income not reported" its own bin; gradient boosting handles gaps itself.
# - **Utilisation above 100%.** Some are over-limit balances, some are clearly
#   not ratios at all (values in the thousands). The scorecard puts them in one
#   "100% or more" bin.
# - **Duplicate rows.** There is no borrower ID, so there is no way to tell a
#   true duplicate from two people with the same numbers. They are kept.
#
# The cleaning rules are fixed in advance and learn nothing from the data, so
# applying the same function to all three piles does not leak.

# %%
train, valid, test = clean(train_raw), clean(valid_raw), clean(test_raw)
y_train, y_valid, y_test = train[TARGET], valid[TARGET], test[TARGET]
print(f"Rows after cleaning: train {len(train):,}, validation {len(valid):,}, test {len(test):,}")

# %% [markdown]
# ## 4. Model A: the scorecard (logistic regression on binned features)
#
# **Logistic regression in one paragraph.** Give every borrower a score that is
# a starting number plus a few numbers added or subtracted depending on their
# characteristics. Then squash the score into a probability between 0 and 1.
# The numbers being added are the **coefficients**, and "training" means
# finding the coefficients that best match who actually defaulted.
#
# **Why bins.** Instead of feeding in raw numbers, each feature is cut into a
# few named groups, for example late payments into "0", "1" and "2+". Each
# group gets its own coefficient, so the model can say "one late payment is a
# lot worse than none, a second is a bit worse again" instead of assuming every
# extra late payment adds the same amount. The bins are round numbers written
# down in `scorecard/binning.py`. Six of the ten features are used: the ones a
# credit officer would reach for first.
#
# Before fitting anything, here is the raw default rate in each utilisation bin
# on the training rows. This is the pattern the model will pick up.

# %%
train_bins, valid_bins, test_bins = bin_features(train), bin_features(valid), bin_features(test)

utilisation = "RevolvingUtilizationOfUnsecuredLines"
bin_summary(train_bins[utilisation], y_train)

# %% [markdown]
# The model cannot read labels like "60-90%", so each bin becomes a 0/1 column
# ("is this borrower in the bin?"). The first bin of each feature is left out
# and serves as the **reference**: every coefficient then means "compared with
# the first bin".

# %%
X_train_a, X_valid_a, X_test_a = one_hot(train_bins), one_hot(valid_bins), one_hot(test_bins)

# scikit-learn's default settings, which include a mild penalty on large coefficients.
scorecard_model = LogisticRegression(max_iter=1000)
scorecard_model.fit(X_train_a, y_train)

coefficients = coefficient_table(scorecard_model.coef_[0], X_train_a.columns)
print(f"Intercept (the starting number): {scorecard_model.intercept_[0]:.3f}")
coefficients

# %%
fig = charts.coefficient_chart(coefficients)
charts.save(fig, FIGURES, "coefficients.png");

# %% [markdown]
# **How to read the coefficients.**
#
# - A positive coefficient means riskier than the reference bin, a negative one
#   means safer. The `odds_ratio` column is easier to say out loud: an odds
#   ratio of 3 means three times the odds of default of the reference bin, with
#   the other five features held the same.
# - Card utilisation climbs steadily: the closer to the limit, the riskier.
# - Past late payments all push risk up, and a 90-day late payment counts for
#   more than a 30-day one.
# - Older age bands are safer than 18-29.
# - Income bins are all close to zero. Once utilisation and payment history
#   are known, income adds little in this data.
# - The three "code 96/98" rows describe the *same* borrowers (the code appears
#   in all three columns at once), so the model splits one effect into three
#   equal parts. Add the three together to get the effect of having the code.
#
# **The model by hand.** Being explainable means anyone can redo the
# calculation. Take the first borrower in the test set, add up the
# coefficients of the bins they fall in, and convert the total to a
# probability with `1 / (1 + e^-score)`.

# %%
borrower = test_bins.iloc[0]
coefficient_of = pd.Series(scorecard_model.coef_[0], index=X_train_a.columns)

score = scorecard_model.intercept_[0]
print(f"{'start (intercept)':<42}{score:>8.3f}")
for feature, label in borrower.items():
    points = coefficient_of.get(f"{feature}: {label}", 0.0)  # reference bins add nothing
    score += points
    print(f"{SHORT_NAMES[feature] + ' = ' + label:<42}{points:>+8.3f}")
print(f"{'total score (log-odds)':<42}{score:>8.3f}")
print(f"\nBy hand:  PD = 1 / (1 + e^-score) = {1 / (1 + np.exp(-score)):.4f}")
print(f"By model: PD = {scorecard_model.predict_proba(X_test_a.iloc[[0]])[0, 1]:.4f}")

# %% [markdown]
# ## 5. Model B: the black box (gradient boosting)
#
# **Gradient boosting in one paragraph.** A decision tree is a flowchart of
# yes/no questions ("utilisation above 80%?" then "ever 90 days late?"). One
# small tree is a weak model. Gradient boosting builds many small trees one
# after another, each one trained to fix the mistakes left by the trees before
# it, and adds them all up. The result is usually more accurate than a simple
# model, but the "reason" for a prediction is spread across dozens of trees,
# which is why it is called a black box.
#
# It gets all ten raw features, no bins, and scikit-learn's default settings.
# No tuning: the point is the comparison, not squeezing out the last decimal.

# %%
boosting_model = HistGradientBoostingClassifier(random_state=SEED)
boosting_model.fit(train[FEATURES], y_train)
print(f"Trees built: {boosting_model.n_iter_}")

# Predicted probability of default (PD) for every borrower, from both models.
SCORECARD, BOOSTING = "Scorecard (logistic)", "Gradient boosting"
pd_valid = {
    SCORECARD: scorecard_model.predict_proba(X_valid_a)[:, 1],
    BOOSTING: boosting_model.predict_proba(valid[FEATURES])[:, 1],
}
pd_test = {
    SCORECARD: scorecard_model.predict_proba(X_test_a)[:, 1],
    BOOSTING: boosting_model.predict_proba(test[FEATURES])[:, 1],
}

# %% [markdown]
# ## 6. How good are the predictions?
#
# ### Why not accuracy
#
# Accuracy is the share of borrowers labelled correctly. It sounds like the
# obvious score, and it is a poor one when defaults are rare. A "model" that
# says *nobody ever defaults* is right about every good borrower and wrong
# about every defaulter:

# %%
nobody_defaults = np.zeros(len(y_test), dtype=int)
print(f"Accuracy of 'nobody defaults':  {accuracy_score(y_test, nobody_defaults):.2%}   (catches 0 of {y_test.sum():,} defaulters)")
for name, predicted in pd_test.items():
    print(f"Accuracy of {name + ':':<22}{accuracy_score(y_test, predicted >= 0.5):.2%}")

# %% [markdown]
# The useless rule scores about 93%, and the real models barely beat it. So
# accuracy cannot tell a good credit model from no model at all. It also
# treats both mistakes as equally bad, when approving a defaulter costs far
# more than declining a good borrower.
#
# ### ROC AUC
#
# What a lender needs is a model that **ranks** borrowers well, so the risky
# ones end up at the bottom of the list. AUC measures that: pick one defaulter
# and one good borrower at random; AUC is the chance the model gives the
# defaulter the higher PD. 0.5 is a coin flip, 1.0 is perfect.
#
# The ROC curve shows the trade-off behind that number. Moving along the curve
# is like making the lender stricter: more defaulters caught (up), but more
# good borrowers wrongly flagged (right).

# %%
roc_curves = {}
for name, predicted in pd_test.items():
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, predicted)
    roc_curves[name] = (false_positive_rate, true_positive_rate, roc_auc_score(y_test, predicted))

fig = charts.roc_chart(roc_curves)
charts.save(fig, FIGURES, "roc_curves.png");

# %%
y_test_values = y_test.to_numpy()


def auc_gap(rows):
    """Gradient boosting AUC minus scorecard AUC on the given test rows."""
    return roc_auc_score(y_test_values[rows], pd_test[BOOSTING][rows]) - roc_auc_score(
        y_test_values[rows], pd_test[SCORECARD][rows]
    )


auc_scorecard, auc_boosting = roc_curves[SCORECARD][2], roc_curves[BOOSTING][2]
gap_low, gap_high = bootstrap_range(auc_gap, n_rows=len(y_test_values), rounds=500, seed=SEED)

# Is the gap about the model, or about the four extra features boosting was given?
six_features = list(BINS)
boosting_six = HistGradientBoostingClassifier(random_state=SEED).fit(train[six_features], y_train)
auc_boosting_six = roc_auc_score(y_test, boosting_six.predict_proba(test[six_features])[:, 1])

print(f"Test AUC, scorecard (6 binned features):          {auc_scorecard:.4f}")
print(f"Test AUC, gradient boosting (10 raw features):    {auc_boosting:.4f}")
print(f"Gap: {auc_boosting - auc_scorecard:.4f}   (bootstrap 95% range {gap_low:.4f} to {gap_high:.4f})")
print(f"Test AUC, gradient boosting on the same 6 features: {auc_boosting_six:.4f}")

# %% [markdown]
# **What the chart shows.** The two curves lie almost on top of each other and
# both are far above the grey coin-flip line. Gradient boosting is ahead by
# less than one hundredth of AUC. The bootstrap range does not include zero,
# so the gap is real and not luck of the draw, but it is small.
#
# The last line splits the gap in two: gradient boosting restricted to the
# scorecard's six features. Compare it with the two lines above it to see how
# much of the gap comes from the fancier model and how much from the four
# extra features.
#
# ## 7. Are the probabilities themselves right? (calibration)
#
# AUC only checks the *order* of borrowers. The approval cutoff in the next
# section is a probability, so the probabilities have to mean what they say:
# of the borrowers given a 10% PD, about 10% should default. To check, sort
# the test borrowers by predicted PD, cut them into ten equal groups, and
# compare the average prediction with what happened in each group.

# %%
calibration = {name: calibration_table(y_test, predicted) for name, predicted in pd_test.items()}

fig = charts.calibration_chart(calibration)
charts.save(fig, FIGURES, "calibration.png");

# %%
for name, table in calibration.items():
    print(name)
    print(table.to_string(index=False, float_format="{:.4f}".format), "\n")

# %% [markdown]
# **What the chart shows.** Each dot is a tenth of the test borrowers. Dots on
# the grey line mean predicted and actual default rates agree. Both models
# stay close to the line where it matters most for the cutoff, in the riskier
# groups on the right. In the safest groups on the left the scorecard's dots
# sit below the line, meaning it predicts a little more risk than there was.
# Both axes use a log scale, which spreads out the low-risk groups; on a plain
# scale they would be squeezed into one corner.
#
# ## 8. From probabilities to an approval cutoff
#
# A model does not approve anyone. A **cutoff** does: approve every applicant
# whose predicted PD is at or below it. A strict cutoff turns away good
# customers; a loose one lets in defaulters. To find the best one we need to
# put dollars on the outcomes.
#
# ### Assumptions (mine, and worth changing)
#
# The dataset has no loan amounts or interest rates, so these are assumed:
#
# | Outcome | Assumed result | A story that gives this number |
# |---|---|---|
# | Approved and repays | **+$1,000** | a $10,000 loan earning about 10% after funding and running costs |
# | Approved and defaults | **-$5,000** | half of the $10,000 is never recovered |
# | Declined | $0 | nothing earned, nothing lost |
#
# With these, one bad loan wipes out the profit from five good ones.
#
# **The break-even PD.** A loan with probability of default `p` is expected to
# earn `(1 - p) x 1,000 - p x 5,000`. That is zero when
# `p = 1,000 / (1,000 + 5,000) = 16.7%`. If a model's probabilities are right,
# the best cutoff should land near that figure.
#
# The cutoff is chosen on the **validation** rows, then scored once on the
# **test** rows. Choosing and scoring on the same rows would flatter the result.

# %%
PROFIT_GOOD = 1_000  # ASSUMPTION: profit on a loan that repays
LOSS_BAD = 5_000  # ASSUMPTION: loss on a loan that defaults
CUTOFFS = np.round(np.arange(0, 1.0001, 0.01), 2)  # 0%, 1%, ... 100%

break_even = break_even_pd(PROFIT_GOOD, LOSS_BAD)
approve_all_valid = profit_at_cutoff(y_valid, pd_valid[SCORECARD], 1.0, PROFIT_GOOD, LOSS_BAD)["profit_per_applicant"]

valid_curves = {
    name: profit_curve(y_valid, predicted, CUTOFFS, PROFIT_GOOD, LOSS_BAD)
    for name, predicted in pd_valid.items()
}

fig = charts.profit_chart(valid_curves, break_even, approve_all_valid)
charts.save(fig, FIGURES, "profit_curve.png");

# %% [markdown]
# **What the chart shows.** Profit per applicant at every cutoff from 0% to
# 50% (beyond that both curves are flat and close to the "approve everyone"
# line). At a cutoff of 0% nobody is approved and profit is zero. Profit rises
# quickly as good borrowers are let in, peaks near the grey break-even line,
# then slips as the cutoff loosens and more defaulters get through. The dots
# mark each model's best cutoff.
#
# Now the honest number: take each model's best cutoff from the validation
# rows and apply it, unchanged, to the test rows.

# %%
def test_results(profit_good: float, loss_bad: float) -> pd.DataFrame:
    """Pick each model's cutoff on validation, then score it on test."""
    rows = []
    for name in [SCORECARD, BOOSTING]:
        curve = profit_curve(y_valid, pd_valid[name], CUTOFFS, profit_good, loss_bad)
        chosen = best_cutoff(curve)["cutoff"]
        result = profit_at_cutoff(y_test, pd_test[name], chosen, profit_good, loss_bad)
        approved = result["good_approved"] + result["bad_approved"]
        rows.append(
            {
                "model": name,
                "loss per bad loan": loss_bad,
                "break-even PD": break_even_pd(profit_good, loss_bad),
                "cutoff (from validation)": chosen,
                "test approval rate": result["approval_rate"],
                "default rate among approved": result["bad_approved"] / approved,
                "test profit per applicant": result["profit_per_applicant"],
            }
        )
    everyone = profit_at_cutoff(y_test, pd_test[SCORECARD], 1.0, profit_good, loss_bad)
    rows.append(
        {
            "model": "Approve everyone",
            "loss per bad loan": loss_bad,
            "break-even PD": break_even_pd(profit_good, loss_bad),
            "cutoff (from validation)": 1.0,
            "test approval rate": 1.0,
            "default rate among approved": y_test.mean(),
            "test profit per applicant": everyone["profit_per_applicant"],
        }
    )
    return pd.DataFrame(rows)


def show(table: pd.DataFrame):
    """Format a results table: dollars as dollars, rates as percentages."""
    return table.style.hide(axis="index").format(
        {
            "loss per bad loan": "${:,.0f}",
            "break-even PD": "{:.1%}",
            "cutoff (from validation)": "{:.0%}",
            "test approval rate": "{:.1%}",
            "default rate among approved": "{:.2%}",
            "test profit per applicant": "${:,.2f}",
        }
    )


base_case = test_results(PROFIT_GOOD, LOSS_BAD)
show(base_case)

# %%
cutoff_a = base_case.loc[0, "cutoff (from validation)"]
cutoff_b = base_case.loc[1, "cutoff (from validation)"]


def profit_gap(rows):
    """Gradient boosting profit minus scorecard profit per applicant, on the given test rows."""
    profit_b = profit_at_cutoff(y_test_values[rows], pd_test[BOOSTING][rows], cutoff_b, PROFIT_GOOD, LOSS_BAD)
    profit_a = profit_at_cutoff(y_test_values[rows], pd_test[SCORECARD][rows], cutoff_a, PROFIT_GOOD, LOSS_BAD)
    return profit_b["profit_per_applicant"] - profit_a["profit_per_applicant"]


profit_a, profit_b, profit_everyone = base_case["test profit per applicant"]
profit_low, profit_high = bootstrap_range(profit_gap, n_rows=len(y_test_values), rounds=500, seed=SEED)

print(f"Scorecard beats approving everyone by ${profit_a - profit_everyone:,.2f} per applicant.")
print(f"Gradient boosting beats the scorecard by ${profit_b - profit_a:,.2f} per applicant")
print(f"  (bootstrap 95% range ${profit_low:,.2f} to ${profit_high:,.2f}, cutoffs held fixed).")
print(f"That gap is {(profit_b - profit_a) / profit_a:.2%} of the scorecard's profit.")

# %% [markdown]
# **What the table shows.** Read the last column. Either model with a cutoff
# is worth far more than approving everyone. The step from the scorecard to
# gradient boosting is small by comparison; check whether the bootstrap range
# printed above includes zero before calling it a real difference.
#
# ## 9. What if the loss assumption is wrong?
#
# The 5,000-dollar loss is the shakiest number in this notebook. Below, the same
# exercise with the loss halved and doubled, keeping the 1,000-dollar profit.

# %%
LOSS_SCENARIOS = [2_500, 5_000, 10_000]

panels = {}
for loss_bad in LOSS_SCENARIOS:
    curves = {
        name: profit_curve(y_valid, predicted, CUTOFFS, PROFIT_GOOD, loss_bad)
        for name, predicted in pd_valid.items()
    }
    panels[loss_bad] = (curves, break_even_pd(PROFIT_GOOD, loss_bad))

fig = charts.profit_sensitivity_chart(panels)
charts.save(fig, FIGURES, "profit_sensitivity.png");

# %%
sensitivity = pd.concat([test_results(PROFIT_GOOD, loss_bad) for loss_bad in LOSS_SCENARIOS])
show(sensitivity)

# %% [markdown]
# **What the chart and table show.** As a bad loan gets more expensive, the
# break-even PD (grey vertical line) moves left, the best cutoff moves left
# with it, fewer applicants are approved, and profit per applicant falls. The
# cutoff is not a property of the model. It is a property of the model *and*
# the economics of the loan. Compare the profit gap between the two models
# across the three scenarios to see when the black box earns its keep.
#
# ## 10. Summary of this run
#
# The cell below collects the headline numbers in one place. The README quotes
# them.

# %%
print(f"Borrowers: {len(raw):,} ({raw[TARGET].mean():.2%} defaulted)")
print(f"Test AUC: scorecard {auc_scorecard:.4f}, gradient boosting {auc_boosting:.4f}, gap {auc_boosting - auc_scorecard:.4f}")
print(f"Assumptions: +${PROFIT_GOOD:,} per good loan, -${LOSS_BAD:,} per bad loan, break-even PD {break_even:.1%}")
for _, row in base_case.iterrows():
    print(
        f"  {row['model']:<22} cutoff {row['cutoff (from validation)']:.0%}, "
        f"approves {row['test approval rate']:.1%}, "
        f"${row['test profit per applicant']:,.2f} per applicant"
    )

# %% [markdown]
# ## 11. What this does not show
#
# - The dollar figures are assumptions. The ranking of the models is from the
#   data; the size of the profit is not.
# - Every loan is treated as the same size with the same profit and loss. Real
#   lenders price by risk and lend different amounts.
# - Declined applicants are assumed to cost nothing. In reality a declined good
#   customer may go to a competitor for good.
# - The data only contains people who already had credit. A real applicant
#   pool includes people who were turned down in the past and never appear
#   here.
# - Age is a feature in both models. Lenders face legal limits on using age,
#   so a production scorecard might have to drop it.
# - The data is from around 2011 and the country is not stated. Nothing here
#   says the same numbers would hold for Canadian borrowers today.
#
# ## 12. Next steps
#
# **TODO(you): stretch goal 1, a points-based scorecard.** Turn Model A into
# the format banks actually use: every bin worth a whole number of points,
# with 20 points doubling the odds of repaying. The recipe (weight of
# evidence, then scaling to points) is in the comment at the bottom of
# `scorecard/binning.py`. Then show the points a declined applicant lost and
# for which reasons.
#
# **TODO(you): stretch goal 2, a fairness and stability check across age
# bands.** For each age band in the test set, compute for both models: the
# approval rate at the chosen cutoff, the default rate among those approved,
# and the AUC inside the band. Questions to answer: does one model decline
# young applicants much more often than the other? Is the scorecard still
# almost as good if age is removed from it? Start from `test_bins["age"]`,
# which already holds each test borrower's age band.

# %%
# TODO(you): stretch goal 2 starts here. A first step:
#
# approved = pd_test[SCORECARD] <= cutoff_a
# pd.DataFrame({"age_band": test_bins["age"], "approved": approved}).groupby("age_band", observed=False)["approved"].mean()
