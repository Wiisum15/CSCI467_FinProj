import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd

import baseline
import linear_regression
import random_forest
import XGBoost
from data import load_data, load_unified
from xgb_final import FINAL_FEATURES, FINAL_PARAMS
from evaluate import mae, r2, rmse


MODELS = ["baseline", "linreg", "xgb", "rf"]

# --data midterm: configurations from the midterm (single dev-set grid searches)
XGB_BEST_PARAMS = {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 5, "subsample": 0.8}

# Best configuration from the dev-set grid search in random_forest.py (results/rf_tuning.csv)
RF_BEST_PARAMS = {"max_features": 0.05, "min_samples_leaf": 1, "max_depth": None}
RF_TREES = 500

# --data unified: final configurations, chosen by grouped 5-fold CV on train
# (XGBoost: src/xgb_final.py; random forest: results/rf_cv_tuning_inst.csv)
RF_FINAL_PARAMS = {"max_features": 1.0, "min_samples_leaf": 1}
# Linear / ridge on institution features: lr must stay below ~0.083 (largest Hessian eigenvalue 24.1),
# lambda chosen by grouped CV with the closed-form solution (notes/experiment_log.md)
LINREG_DEFAULTS = {"midterm": {"lr": 0.2, "l2": 1e-5}, "unified": {"lr": 0.05, "l2": 3e-4}}


def score(name, y_train, train_pred, y_eval, eval_pred):
    return (name, rmse(y_train, train_pred), rmse(y_eval, eval_pred), mae(y_eval, eval_pred), r2(y_eval, eval_pred))


def run_baselines(training_set, tuning_set, eval_set):
    raw_mean = baseline.fit_mean(training_set)
    major_mean = baseline.fit_mean_major(training_set)
    y_train = training_set["EARN_MDN_4YR"]
    y_eval = eval_set["EARN_MDN_4YR"]
    return [
        score("Overall mean",
              y_train, baseline.predict_maj(training_set, raw_mean),
              y_eval, baseline.predict_maj(eval_set, raw_mean)),
        score("Major mean",
              y_train, baseline.predict_mean_major(training_set, major_mean, raw_mean),
              y_eval, baseline.predict_mean_major(eval_set, major_mean, raw_mean)),
    ]


def run_linear_regression(training_set, tuning_set, eval_set, learning_rate, epochs, l2_values, institution=False):
    # institution=True: same features as the tree models (program + institution + CIP family)
    features = linear_regression.institution_features() if institution else (None, None)
    X_train, X_eval = linear_regression.prepare_features(training_set, eval_set, *features)
    y_train = training_set["EARN_MDN_4YR"].to_numpy(dtype=float)
    y_eval = eval_set["EARN_MDN_4YR"].to_numpy(dtype=float)
    rows = []
    for l2 in l2_values:
        weights, bias = linear_regression.gradient_descent(X_train, y_train, learning_rate, epochs, l2=l2)
        name = "Linear regression" if l2 == 0 else f"Ridge regression (l2={l2:g})"
        rows.append(score(f"{name} (GD, lr={learning_rate}, epochs={epochs})",
                          y_train, linear_regression.predict(X_train, weights, bias),
                          y_eval, linear_regression.predict(X_eval, weights, bias)))
    return rows


def run_xgboost_final(training_set, eval_set):
    # Final model: institution features, fixed tree count (no early stopping on dev)
    (X_train, y_train), (X_eval, y_eval) = XGBoost.prepare(FINAL_FEATURES, training_set, eval_set)
    model = XGBoost.train_model(X_train, y_train, **FINAL_PARAMS)
    return [score("XGBoost (final)", y_train, model.predict(X_train), y_eval, model.predict(X_eval))]


def run_random_forest_final(training_set, eval_set):
    columns = random_forest.fit_columns(training_set, FINAL_FEATURES)
    X_train, y_train = random_forest.build_features(training_set, columns, FINAL_FEATURES)
    X_eval, y_eval = random_forest.build_features(eval_set, columns, FINAL_FEATURES)
    model = random_forest.train_model(X_train, y_train, n_estimators=RF_TREES, oob=False, **RF_FINAL_PARAMS)
    return [score("Random forest (final)", y_train, model.predict(X_train), y_eval, model.predict(X_eval))]


def run_xgboost(training_set, tuning_set, eval_set):
    # Midterm results: original 7 features on the midterm split (load_data)
    (X_train, y_train), (X_dev, y_dev), (X_eval, y_eval) = XGBoost.prepare(
        "midterm", training_set, tuning_set, eval_set)
    # Early stopping always watches the dev set, never the test set
    model = XGBoost.train_model(X_train, y_train, X_dev, y_dev, n_estimators=2000, **XGB_BEST_PARAMS)
    return [score("XGBoost (tuned)", y_train, model.predict(X_train), y_eval, model.predict(X_eval))]


def run_random_forest(training_set, tuning_set, eval_set):
    # Midterm results: original 7 features on the midterm split (load_data)
    columns = random_forest.fit_columns(training_set, "midterm")
    X_train, y_train = random_forest.build_features(training_set, columns, "midterm")
    X_eval, y_eval = random_forest.build_features(eval_set, columns, "midterm")
    model = random_forest.train_model(X_train, y_train, n_estimators=RF_TREES, **RF_BEST_PARAMS)
    return [score("Random forest (tuned)", y_train, model.predict(X_train), y_eval, model.predict(X_eval))]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and compare earnings prediction models.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS,
                        help="which models to run (default: all)")
    parser.add_argument("--data", choices=["unified", "midterm"], default="unified",
                        help="unified: final-report grouped split, linear models on the 7 program features and "
                             "tree models on all institution features (default); "
                             "midterm: the midterm random split and 7 features, reproducing the midterm results")
    parser.add_argument("--split", choices=["dev", "test"], default="dev",
                        help="set to evaluate on (default: dev; use test only for final results)")
    parser.add_argument("--lr", type=float, default=None,
                        help="gradient descent learning rate (default: 0.2 midterm, 0.05 unified)")
    parser.add_argument("--epochs", type=int, default=20000, help="gradient descent epochs")
    parser.add_argument("--l2", type=float, default=None,
                        help="ridge penalty (default: 1e-5 midterm, chosen on dev; 3e-4 unified, chosen by grouped CV). "
                             "Plain linear regression also runs")
    args = parser.parse_args()

    training_set, tuning_set, testing_set = load_unified() if args.data == "unified" else load_data()
    final = args.data == "unified"
    lr = args.lr if args.lr is not None else LINREG_DEFAULTS[args.data]["lr"]
    l2 = args.l2 if args.l2 is not None else LINREG_DEFAULTS[args.data]["l2"]
    eval_set = tuning_set if args.split == "dev" else testing_set

    rows = []
    if "baseline" in args.models:
        rows += run_baselines(training_set, tuning_set, eval_set)
    if "linreg" in args.models:
        rows += run_linear_regression(training_set, tuning_set, eval_set, lr, args.epochs, [0.0, l2],
                                      institution=final)
    if "xgb" in args.models:
        rows += run_xgboost_final(training_set, eval_set) if final else run_xgboost(training_set, tuning_set, eval_set)
    if "rf" in args.models:
        rows += (run_random_forest_final(training_set, eval_set) if final
                 else run_random_forest(training_set, tuning_set, eval_set))

    split = args.split.capitalize()
    results = pd.DataFrame(rows, columns=["Model", "Train RMSE", f"{split} RMSE", f"{split} MAE", f"{split} R2"])
    dollars = "${:,.0f}".format
    print(f"Evaluated on the {args.split} set ({len(eval_set):,} programs, {args.data} data)")
    print(results.to_string(index=False, formatters={
        "Train RMSE": dollars,
        f"{split} RMSE": dollars,
        f"{split} MAE": dollars,
        f"{split} R2": "{:.3f}".format,
    }))
