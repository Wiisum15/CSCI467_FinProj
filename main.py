import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd

import baseline
import linear_regression
import XGBoost
from data import load_data
from evaluate import mae, rmse


MODELS = ["baseline", "linreg", "xgb"]

# Best configuration from the dev-set grid search in XGBoost.py (results/xgb_tuning.csv)
XGB_BEST_PARAMS = {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.8}


def run_baselines(training_set, tuning_set):
    raw_mean = baseline.fit_mean(training_set)
    major_mean = baseline.fit_mean_major(training_set)
    y_train = training_set["EARN_MDN_4YR"]
    y_dev = tuning_set["EARN_MDN_4YR"]
    return [
        ("Overall mean",
         rmse(y_train, baseline.predict_maj(training_set, raw_mean)),
         rmse(y_dev, baseline.predict_maj(tuning_set, raw_mean)),
         mae(y_dev, baseline.predict_maj(tuning_set, raw_mean))),
        ("Major mean",
         rmse(y_train, baseline.predict_mean_major(training_set, major_mean, raw_mean)),
         rmse(y_dev, baseline.predict_mean_major(tuning_set, major_mean, raw_mean)),
         mae(y_dev, baseline.predict_mean_major(tuning_set, major_mean, raw_mean))),
    ]


def run_linear_regression(training_set, tuning_set, learning_rate, epochs, l2_values):
    X_train, X_dev = linear_regression.prepare_features(training_set, tuning_set)
    y_train = training_set["EARN_MDN_4YR"].to_numpy(dtype=float)
    y_dev = tuning_set["EARN_MDN_4YR"].to_numpy(dtype=float)
    rows = []
    for l2 in l2_values:
        weights, bias = linear_regression.gradient_descent(X_train, y_train, learning_rate, epochs, l2=l2)
        name = "Linear regression" if l2 == 0 else f"Ridge regression (l2={l2:g})"
        rows.append((f"{name} (GD, lr={learning_rate}, epochs={epochs})",
                     rmse(y_train, linear_regression.predict(X_train, weights, bias)),
                     rmse(y_dev, linear_regression.predict(X_dev, weights, bias)),
                     mae(y_dev, linear_regression.predict(X_dev, weights, bias))))
    return rows


def run_xgboost(training_set, tuning_set):
    categories = XGBoost.fit_categories(training_set)
    X_train, y_train = XGBoost.build_features(training_set, categories)
    X_dev, y_dev = XGBoost.build_features(tuning_set, categories)
    model = XGBoost.train_model(X_train, y_train, X_dev, y_dev, n_estimators=2000, **XGB_BEST_PARAMS)
    return [
        ("XGBoost (tuned)",
         rmse(y_train, model.predict(X_train)),
         rmse(y_dev, model.predict(X_dev)),
         mae(y_dev, model.predict(X_dev))),
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare earnings prediction models.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS,
                        help="which models to run (default: all)")
    parser.add_argument("--lr", type=float, default=0.2, help="gradient descent learning rate")
    parser.add_argument("--epochs", type=int, default=20000, help="gradient descent epochs")
    parser.add_argument("--l2", type=float, default=1e-5,
                        help="ridge penalty, chosen on dev in src/ridge_sweep.py (plain linear regression also runs)")
    args = parser.parse_args()

    training_set, tuning_set, testing_set = load_data()

    rows = []
    if "baseline" in args.models:
        rows += run_baselines(training_set, tuning_set)
    if "linreg" in args.models:
        rows += run_linear_regression(training_set, tuning_set, args.lr, args.epochs, [0.0, args.l2])
    if "xgb" in args.models:
        rows += run_xgboost(training_set, tuning_set)

    results = pd.DataFrame(rows, columns=["Model", "Train RMSE", "Dev RMSE", "Dev MAE"])
    print(results.to_string(index=False, formatters={
        "Train RMSE": "${:,.0f}".format,
        "Dev RMSE": "${:,.0f}".format,
        "Dev MAE": "${:,.0f}".format,
    }))
