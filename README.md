# Predicting Post-Completion Earnings of Bachelor’s Programs

---

> **This project aims to predict the post-completion earnings of bachelor's programs based on various factors such as institution type, distance learning availability, and program characteristics.**
---
## Methodology

### Dataset

The dataset used in this project is sourced from the U.S. Department of Education College Scorecard’s most recent field-of-study
cohort of graduates (2015-2020) and contains information on various bachelor's programs across different institutions. The dataset includes details such as institution name, program description, credit level, control type, distance learning availability, main campus status, and post-completion earnings data.

### Model Comparison

Currently uses linear regression with gradient descent as a baseline for comparison. Primary machine learning model to be implemented is **XGBoost**. Will later add implementation of MLP and others.

### Evaluation

Will begin with RMSE as error measure. Will add more as needed.
Data set split at random. 70% to training, 15% to development, and 15% to testing.

Models predict `EARN_MDN_4YR` (median earnings 4 years after completion) from the following pre-enrollment features:

| Feature | Description | Type |
|---|---|---|
| `CIPCODE` | Major (field of study) | Categorical |
| `CONTROL` | Institution type: public, private nonprofit, private for-profit | Categorical |
| `DISTANCE` | Attendance type: in-person, online, or hybrid | Categorical |
| `MAIN` | Main campus vs. branch campus | Binary |
| `IPEDSCOUNT1`, `IPEDSCOUNT2` | Program size (number of graduates) | Numeric |
| `DEBT_ALL_STGP_ANY_MDN` | Median student debt at completion | Numeric |

Gender and Pell Grant status will be evaluated as additional features in later models.

### Data Loading (`src/data.py`)

`load_data(file_path, seed=42)` returns `(training_set, tuning_set, testing_set)` as pandas DataFrames:

1. **Load** only the needed columns from `academic_data/Most-Recent-Cohorts-Field-of-Study.csv`. `UNITID`, `OPEID6`, and `CIPCODE` are read as strings to preserve leading zeros.
2. **Convert** `IPEDSCOUNT1`, `IPEDSCOUNT2`, `DEBT_ALL_STGP_ANY_MDN`, and `EARN_MDN_4YR` to numeric; privacy-suppressed values (`PS`) become NaN.
3. **Filter** to bachelor's programs (`CREDLEV == 3`) and drop rows missing earnings, debt, or program counts.
4. **Shuffle** with a fixed seed and split 70/15/15 into training, development, and test sets (16,361 / 3,505 / 3,507 rows).

Sample rows from `training_set` (one row per institution × major):

| UNITID | OPEID6 | INSTNM | CONTROL | MAIN | CIPCODE | CIPDESC | CREDLEV | IPEDSCOUNT1 | IPEDSCOUNT2 | DEBT_ALL_STGP_ANY_MDN | EARN_MDN_4YR | DISTANCE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 174075 | 004069 | University of Minnesota-Crookston | Public | 1 | 5100 | Health Services/Allied Health/Health Sciences, General. | 3 | 12.0 | 14.0 | 24954.0 | 53776.0 | 1 |
| 151786 | 001821 | Marian University | Private, nonprofit | 1 | 1312 | Teacher Education and Professional Development, Specific Levels and Methods. | 3 | 35.0 | 32.0 | 27000.0 | 50399.0 | 1 |
| 208646 | 003193 | Eastern Oregon University | Public | 1 | 3000 | Multi-/Interdisciplinary Studies, General. | 3 | 42.0 | 46.0 | 37568.0 | 42838.0 | 3 |

`EARN_MDN_4YR` is the prediction target; `UNITID`, `OPEID6`, `INSTNM`, and `CIPDESC` are identifiers kept for error analysis, not model features.

Outcome columns (`EARN_*` other than the target, `*_NAT`, `BBRR*`) are never loaded, to prevent target leakage. The raw CSV is not tracked in git; download it from the [College Scorecard data page](https://collegescorecard.ed.gov/data/) and place it in `academic_data/`.

### Linear Regression (`src/linear_regression.py`)

Linear regression trained from scratch with batch gradient descent (NumPy only) to minimize MSE:

1. **Prepare features** (`prepare_features`): numeric features (`IPEDSCOUNT1`, `IPEDSCOUNT2`, `DEBT_ALL_STGP_ANY_MDN`) are standardized using training-set mean and standard deviation. Categorical features (`CONTROL`, `DISTANCE`, `MAIN`, `CIPCODE`) are one-hot encoded; development columns are aligned to the training columns, so majors unseen in training get all-zero indicators. This yields 298 features.
2. **Train** (`gradient_descent`): weights start at zero and the bias at the mean training earnings. Each epoch computes predictions over the full training set and updates parameters with the MSE gradients `dw = (2/n) Xᵀ(ŷ − y)` and `db = 2 · mean(ŷ − y)`. Defaults: `learning_rate=0.01`, `epochs=5000`.
3. **Evaluate**: `predict` computes `Xw + b`; training and development RMSE are reported in dollars.

Run with `python src/linear_regression.py`.

### Random Forest (`src/random_forest.py`)

A bagged ensemble of regression trees (scikit-learn `RandomForestRegressor`) on the same seven features:

1. **Prepare features** (`build_features`): categorical features (`CIPCODE`, `CONTROL`, `DISTANCE`) are one-hot encoded and aligned to the training columns (297 features); numeric features are left unscaled, since trees only split on thresholds.
2. **Train**: each tree is grown on a bootstrap sample of the training set, considering a random subset of features at each split; the prediction is the average over trees. Out-of-bag (OOB) RMSE is reported as a second check alongside dev RMSE.
3. **Tune**: grid search on dev over `max_features` (0.05–1.0), `min_samples_leaf` (1–10) and `max_depth` (None, 20), then a curve of dev RMSE against the number of trees. Best: `max_features=0.05`, `min_samples_leaf=1`, `max_depth=None`, 500 trees.

Run with `python src/random_forest.py` (writes `results/rf_tuning.csv`, `results/rf_tree_count.csv`, `results/rf_dev_predictions.csv`).

---

## Reproducing the results

All results come from these commands, run from the repository root:

| Command | Produces |
|---|---|
| `python main.py` | Dev-set comparison of every model (Train RMSE, Dev RMSE, Dev MAE, Dev R²) |
| `python main.py --split test` | Final test-set comparison; run once, after all hyperparameters are fixed |
| `python src/gd_sweep.py` | Learning-rate × epochs sweep for linear regression and the loss curve (`results/gd_sweep.csv`, `results/gd_loss_curve.png`) |
| `python src/ridge_sweep.py` | Ridge penalty sweep (`results/ridge_sweep.csv`) |
| `python src/XGBoost.py` | XGBoost grid search, feature importance, dev predictions (`results/xgb_*.csv`) |
| `python src/random_forest.py` | Random forest grid search, tree-count curve, feature importance, dev predictions (`results/rf_*.csv`) |

On macOS, XGBoost needs the OpenMP runtime: `brew install libomp`.

---


## Requirements

- Python 3.8 or higher
- See `requirements.txt` (NumPy, pandas, scikit-learn, XGBoost, Matplotlib)
---
## Quickstart

To quick start, follow these steps:

1. Clone the repository: `git clone https://github.com/Wiisum15/CSCI467_FinProj.git`
2. Navigate to the project directory: `cd CSCI467_FinProj`
3. Install the required packages: `pip install -r requirements.txt`
4. Run the main script: `python main.py`