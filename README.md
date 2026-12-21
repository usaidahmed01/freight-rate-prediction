# Freight Rate Prediction

Predicting the price of a truck load from its lane, distance, equipment, weight and date.
Built for the Spotter Machine Learning Engineer assessment.

**Result:** 1.82% mean absolute percentage error (MAPE) on a held-out time period, against 3.77% for a simple baseline.

**Video walkthrough:** [Loom (4 min)](https://www.loom.com/share/76ac1c91896d4d229181461f790e2cba) · **Report:** [report/report.pdf](report/report.pdf)

## Results

Trained on January to August 2025, tested on September and October 2025:

| Model | MAE | MAPE |
|---|---|---|
| Baseline: average rate per mile by distance band and equipment | $80.9 | 3.77% |
| Linear Regression | $93.5 | 4.08% |
| **Gradient Boosting (final)** | **$42.4** | **1.82%** |
| Gradient Boosting + daily market feature (rejected) | $114.9 | 4.80% |

The result holds across four walk-forward splits (1.72% to 2.15% MAPE).

## Key findings

- **`quote_signal` is a trap.** In some months it matches the rate per mile within ~1%, in others it runs in the opposite direction, and in August it has no relationship. Nothing tells us which pattern November and December follow, so it is not used.
- **A random split would give a misleading score.** The loads to predict (Nov to Dec) come after all labelled data (Jan to Oct), so validation is time-based: train on earlier months, test on later ones.
- **A feature that looked good failed the time test.** The daily average market index had a 0.66 correlation with daily rates, but it raised the error in every walk-forward split, because the market and rates stopped moving together after the summer. It was dropped.
- **Data quality:** 292 negative weights (sign errors), missing weights and market index values, and 676 loads (1.4%) with impossible rates per mile, separated from normal loads by clear gaps.
- **8 cities in the validation set never appear in training** (12% of loads). The model uses coordinates and distance instead of city names, so it can still price them.

## Approach

1. **Cleaning** (`src/clean.py`): absolute value for negative weights; missing weight filled with the training median for the same equipment; missing market index filled with the same day's average; suspicious rates (below $1.25 or above $4.00 per mile) removed from training only. All fill values are learned from training data, so no information leaks from the test period.
2. **Features** (`src/features.py`): distance, weight, pickup and delivery coordinates, equipment (one-hot), day of week.
3. **Target:** rate per mile, multiplied back by distance for the final price. This puts all loads on one scale ($1.5 to $3.5 per mile instead of $60 to $7,000).
4. **Validation** (`notebooks/02_model_experiments.ipynb`): time-based split plus walk-forward checks over four periods.
5. **Final model** (`src/train_predict.py`): scikit-learn `HistGradientBoostingRegressor`, retrained on all of January to October.

## December chart

Fixed inputs (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb), only the date changes:

![December prediction chart](scorer_results/candidate_december.png)

Predictions stay between $811 and $830 (about $2.28 per mile), close to the $2.26 per mile average of the 21 Dry Van loads on this lane in the training data. The weekly wave comes from day of week, the only input that changes.

## Project structure

```
src/clean.py                          data cleaning
src/features.py                       feature engineering
src/train_predict.py                  trains the final model and writes the submission files
notebooks/01_eda.ipynb                data exploration and quality checks
notebooks/02_model_experiments.ipynb  model comparison and walk-forward validation
report/report.pdf                    written report
validation_predictions.csv            final predictions for the 12,000 validation loads
december_predictions.csv              predictions for the December chart
```

## How to run

1. Create an environment with Python 3.14 and install the dependencies:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
```

2. Put the assessment data in `data/` with these names (the raw data is not included in this repository):

```
data/train_test.csv
data/validation.csv
data/validation_predictions_template.csv
data/december_chart_inputs.csv
```

3. Train the model and write `validation_predictions.csv` and `december_predictions.csv`:

```
python src/train_predict.py
```

4. Validate both files and create the December chart:

```
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

Training takes a few seconds on a laptop.

## Limitations and next steps

- The training data has no December, so the model does not know about holiday effects.
- Loads with unseen cities rely on coordinates only; their error should be monitored.
- The model uses default hyperparameters; tuning on the walk-forward splits is the next step.
- If the cause of `quote_signal` reversing were known, it could become a very strong feature.