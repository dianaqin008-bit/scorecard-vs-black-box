# Scorecard vs Black Box

A credit model comparison that ends in an approval cutoff and a dollar figure, not an accuracy score.

![Profit per applicant at each approval cutoff, for both models](figures/profit_curve.png)

## The question

A bank must be able to tell a declined applicant why they were declined. That is easy with a simple model that reads like a table and hard with gradient boosting. How much predictive power does the simple model give up, and which approval cutoff makes the most money with each one?

## Findings

- Gradient boosting ranks borrowers only slightly better than the scorecard. The test AUC is 0.8604 against 0.8523, a gap of 0.0082 with a bootstrap 95% range of 0.0049 to 0.0117. The gap is real, and it is small.
- Using a model at all matters far more than which model. Under the assumed economics (a good loan earns $1,000, a bad loan loses $5,000), the scorecard earns $713.67 per applicant and boosting $719.07, against $599.00 for approving everyone. The step from no model to the scorecard is worth about $115 per applicant; the step from the scorecard to boosting is worth $5.40.
- The black box is worth more when a default costs more. If a bad loan loses $10,000, boosting earns $13.44 more per applicant than the scorecard. If it loses $2,500, the difference is $1.40.
- For a lender that has to explain every decline, I would start with the scorecard. Before trusting that, I would want real loan amounts and loss figures, because every dollar figure here rests on assumptions.

## Results from the first run (2026-12-20)

These are the numbers the notebook produced with `SEED = 0`. They describe this dataset and these assumptions only.

**Data.** 150,000 borrowers, of whom 10,026 (6.68%) went 90 or more days past due within two years. Split 60/20/20 into train, validation and test, stratified. One row with age 0 was dropped.

**Ranking power on the 30,000 test borrowers.**

| Model | Test ROC AUC |
|---|---|
| Scorecard: logistic regression on 6 binned features | 0.8523 |
| Gradient boosting on all 10 raw features | 0.8604 |
| Gradient boosting on the scorecard's 6 features (a check) | 0.8535 |

The gap between the first two is 0.0082, with a bootstrap 95% range of 0.0049 to 0.0117.

Accuracy, for contrast: a rule that says nobody defaults scores 93.32%, the scorecard 93.73%, gradient boosting 93.81%.

**Profit, under assumed economics.** The dataset has no loan amounts, so these are assumptions: a loan that repays earns $1,000, a loan that defaults loses $5,000, a declined applicant earns $0. The break-even probability of default is then 16.7%. Each model's cutoff was chosen on the validation rows and scored on the test rows.

| Policy | Cutoff (approve at or below) | Approved | Default rate among approved | Test profit per applicant |
|---|---|---|---|---|
| Scorecard | 14% | 89.4% | 3.37% | $713.67 |
| Gradient boosting | 16% | 89.3% | 3.25% | $719.07 |
| Approve everyone | none | 100% | 6.68% | $599.00 |

Gradient boosting earned $5.40 more per applicant than the scorecard (0.76% more), with a bootstrap 95% range of $0.80 to $10.03 holding the cutoffs fixed.

**If the loss assumption changes** (profit on a good loan kept at $1,000):

| Loss per bad loan | Break-even PD | Scorecard: cutoff, approved, profit | Gradient boosting: cutoff, approved, profit | Approve everyone |
|---|---|---|---|---|
| $2,500 | 28.6% | 22%, 93.4%, $800.90 | 32%, 94.5%, $802.30 | $766.08 |
| $5,000 | 16.7% | 14%, 89.4%, $713.67 | 16%, 89.3%, $719.07 | $599.00 |
| $10,000 | 9.1% | 8%, 80.2%, $581.03 | 7%, 76.9%, $594.47 | $264.83 |

Caveats on these numbers:

- The dollar amounts are assumptions, so the profit levels are illustrations. Only the comparison between policies comes from the data.
- The profit curve is nearly flat around its peak, so the exact best cutoff moves by a few points from sample to sample (see the 22% against 32% in the first row above).
- One train/validation/test split, one seed. A different seed will move the third decimal of the AUCs.

Charts: [coefficients](figures/coefficients.png), [ROC curves](figures/roc_curves.png), [calibration](figures/calibration.png), [profit curve](figures/profit_curve.png), [profit under three loss assumptions](figures/profit_sensitivity.png).

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Open `notebooks/analysis.ipynb` in Jupyter and choose Run All, or run it from the terminal:

```bash
jupytext --to ipynb notebooks/analysis.py
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

The first run downloads about 3 MB from OpenML into `data/raw/`. Later runs read that copy. The whole notebook takes under a minute.

`notebooks/analysis.py` is the same notebook as plain text, which is easier to review on GitHub. If you edit the `.ipynb` in Jupyter, run `jupytext --to py:percent notebooks/analysis.ipynb` to bring the `.py` file up to date.

Run the tests (no download needed):

```bash
pytest
```

## How it works

| File | What it does |
|---|---|
| `scorecard/data.py` | Downloads the data, checks it is the right file, cleans it, splits it |
| `scorecard/binning.py` | Bin definitions, binning, 0/1 columns, coefficient table |
| `scorecard/evaluate.py` | Calibration table and the bootstrap range |
| `scorecard/profit.py` | Break-even PD, profit at a cutoff, profit curve, best cutoff |
| `scorecard/charts.py` | The matplotlib charts |
| `notebooks/analysis.py` | The analysis, written as a short report (`.ipynb` is the executed copy) |
| `tests/` | Checks binning, profit and calibration against examples worked out by hand |

**Split first.** The rows are split 60/20/20 before anything is looked at. The models learn from the training rows, the cutoff is chosen on the validation rows, and the test rows are only used to report results. Bin edges and cleaning rules are fixed in advance, so nothing is learned from the test rows.

**Cleaning.** The three past-due counts contain the codes 96 and 98, which are not counts; they become missing values. One row with age 0 is dropped. Missing income is kept as its own group.

**Model A, the scorecard.** Six features are cut into named bins (for example late payments into 0, 1, 2+). A logistic regression gives each bin a coefficient, read as "how much riskier than the first bin". The notebook reproduces one borrower's probability by hand from the coefficient table.

**Model B, the black box.** scikit-learn's `HistGradientBoostingClassifier` with default settings on all ten raw features.

**Comparison.** ROC AUC measures how well each model ranks borrowers. The calibration chart checks that a predicted 10% means about 10% actually default. Accuracy is shown only to explain why it is the wrong score when 93% of borrowers repay.

**Profit curve.** Approve everyone whose predicted probability of default is at or below a cutoff. Each approved good loan earns the assumed profit, each approved bad loan costs the assumed loss. Sweep the cutoff from 0% to 100% and take the peak. In theory the peak sits at `profit / (profit + loss)`.

## Data

"Give Me Some Credit", the training file of a 2011 Kaggle competition, read from the copy on [OpenML, dataset 45577](https://www.openml.org/d/45577), which needs no login.

| Item | Value |
|---|---|
| Rows | 150,000 borrowers, one row each (a single snapshot, not a time series) |
| Target | `SeriousDlqin2yrs`: 90 days past due or worse in the next two years |
| Features | 10: card utilisation, age, three past-due counts, debt ratio, monthly income, open credit lines, real-estate loans, dependents |
| Licence | OpenML lists the licence as "Public". The original source is the Kaggle competition, which has its own rules; I have not confirmed that they allow redistribution, so the raw file is not committed to this repo |
| Citation | Credit Fusion and Will Cukierski. Give Me Some Credit. Kaggle, 2011. https://kaggle.com/competitions/GiveMeSomeCredit |

## Limitations

- The profit and loss per loan are assumptions. The dataset has no loan amounts, interest rates or recoveries.
- Every loan is treated as identical. Real lenders lend different amounts and charge riskier borrowers more.
- The data only covers people who already had credit. People who were declined in the past never appear, so a model trained here may misjudge a real applicant pool.
- Age is a feature in both models. Lenders face legal limits on using age, so a production scorecard might have to leave it out.
- The data is from around 2011 and the country is not stated. Nothing here shows the results carry over to Canadian borrowers today.
- The file has no borrower ID, so exact duplicate rows (268 in the training set) cannot be told apart from coincidences and were kept.
- The data dictionary says the features describe the past, and no single feature predicts suspiciously well, but the file alone cannot prove when each number was measured.
- No tuning of either model, and one random split.

## Roadmap

- [x] Honest train/validation/test split and cleaning rules
- [x] Scorecard and gradient boosting models
- [x] ROC, calibration and profit charts
- [x] Tests for binning and the profit curve
- [x] Write the Findings section
- [ ] Replace the assumed profit and loss with numbers you can defend
- [ ] Points-based scorecard: weight of evidence, points to double the odds (recipe at the bottom of `scorecard/binning.py`)
- [ ] Fairness and stability check across age bands (starting point in the last cell of the notebook)
