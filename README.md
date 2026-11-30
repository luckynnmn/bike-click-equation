# Bicycle Search-Ad Click Equation (Linear Regression / Normal Equation)

One script, one job: turn the Kaggle "Bicycle Sales 2025" ad data into a
plain-language **click equation** a marketer can read:

    P(click) = baseline chance + adjustment for targeting + adjustment for device + adjustment for age ...

It is a Linear Probability Model (OLS on a 0/1 click flag) solved with the
Normal Equation `beta = (X'X)^-1 X'y`, with robust (HC3) standard errors.
It is meant to **prioritise budget tests**, not to forecast clicks or sales.

## Run

```bash
pip install -r requirements.txt
python build_equation.py               # simple story model: Targeting + Device + Age
python build_equation.py --model full  # all 8 usable attributes, for comparison
python robustness_checks.py            # every robustness number used in the paper
```

`robustness_checks.py` writes `robust_*.csv`, `robustness_summary.txt`, `chart_eda.png`,
`chart_oof_deciles.png` and `chart_learning_curve.png` to `outputs/`. Both scripts use the
same 80/20 split (seed 42) and the same 5 cross-validation folds, so their numbers agree.

## What you get in `outputs/`

| File | Use it for |
|---|---|
| `equation_<model>.txt` | The equation in words + how good the model is (R², RMSE, AUC, top/bottom 10%) |
| `coefficients_<model>.csv` | Every term: effect in percentage points, robust SE, p-value, number of ads behind it |
| `chart_coefficients_<model>.png` | "What moves the chance of a click" bar chart with 95% intervals |
| `chart_lift_<model>.png` / `decile_lift_<model>.csv` | Actual click rate when ads are sorted by score |
| `segment_ranking_<model>.csv` | Every combination in the data, ranked by predicted click chance (the "playbook") |
| `test_scored_<model>.csv` | The 262 unlabelled Kaggle test ads, scored and ranked |

## Cleaning applied

- Dropped `Unnamed: 0`, `Unnamed: 0.1` (index copies), `Format.1` (duplicate of `Format`),
  `Platform Type` (always "Search").
- `wCTR (%)` is renamed to `click`: despite the name it only takes 0 or 1.
- Baseline (reference) ad = the most common profile: Target queries, Desktop, 35-44,
  Graphic, Male, brand "Not specified", purchasing power "Other", group "Bike Buy".
  Change `REFERENCE` at the top of the script to use another baseline.

## How to read the numbers

- Coefficients are associations in **percentage points**, not causal effects.
- Terms flagged "small group" (fewer than 100 ads) are shown but should not drive decisions.
- Low R² is expected: the data has no ad copy, bids, timing or impressions.
  The useful signal is in ranking (AUC, top/bottom decile), not in R².
- Validation numbers come from a fixed 80/20 stratified split (seed 42) plus 5-fold CV;
  they can differ slightly from numbers produced with another split.
