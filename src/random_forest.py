"""Random forest on the unified program x institution data (final report).

Uses the same rows, split and feature columns as XGBoost.py so the two models are directly
comparable, and is tuned with the same grouped 5-fold CV on train (folds grouped by OPEID6,
identical to xgb_feature_groups.py). Dev is only used for the final reference score.

Run: python src/random_forest.py [--features {midterm,midterm_cip,inst_nofamily,inst,inst_outcome}]
Output: results/rf_cv_tuning_<features>.csv, results/rf_tree_count.csv,
        results/rf_dev_predictions_<features>.csv
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

import XGBoost as xg
from data import load_unified
from evaluate import mae, rmse


TARGET = "EARN_MDN_4YR"
SEED = 82
N_FOLDS = 5
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def fit_columns(train_df, feature_set="inst"):
    # One-hot column layout comes from the training set only
    return build_features(train_df, feature_set=feature_set)[0].columns


def build_features(df, columns=None, feature_set="inst"):
    # Same feature columns as XGBoost (XGBoost.FEATURE_SETS), so both models see identical inputs.
    # Trees need no scaling, so numeric features are passed through unchanged; missing numeric
    # values stay NaN (RandomForestRegressor supports NaN since scikit-learn 1.4).
    # Categorical features are one-hot encoded (a missing category becomes its own indicator);
    # when columns is given, they are aligned to it, so categories unseen in training get all zeros.
    categorical, numeric = xg.resolve_features(feature_set)
    df = xg.add_derived(df)
    X = df[categorical + numeric].copy()
    for col in categorical:
        X[col] = X[col].astype(str)
    X = pd.get_dummies(X, columns=categorical, dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    y = df[TARGET].to_numpy(dtype=float)
    return X, y


def train_model(X_train, y_train, n_estimators=500, oob=True, **params):
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        oob_score=oob,
        n_jobs=-1,
        random_state=SEED,
        **params,
    )
    model.fit(X_train, y_train)
    return model


def cross_validate(training_set, folds, feature_set, params, n_estimators):
    """Per-fold RMSE for one configuration. Folds are grouped by institution."""
    fold_rmse = []
    for fit_idx, val_idx in folds:
        fit_df, val_df = training_set.iloc[fit_idx], training_set.iloc[val_idx]
        columns = fit_columns(fit_df, feature_set)
        X_fit, y_fit = build_features(fit_df, columns, feature_set)
        X_val, y_val = build_features(val_df, columns, feature_set)
        model = train_model(X_fit, y_fit, n_estimators=n_estimators, oob=False, **params)
        fold_rmse.append(rmse(y_val, model.predict(X_val)))
    return np.array(fold_rmse)


def tune(training_set, folds, feature_set, grid, n_estimators=200):
    """Grid search scored by grouped CV on train. OOB error is not used for selection: it samples
    rows, so programs from the same institution sit on both sides and favor memorizing schools."""
    results = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values))
        start = time.time()
        fold_rmse = cross_validate(training_set, folds, feature_set, params, n_estimators)
        results.append({**params, "cv_rmse": fold_rmse.mean(), "cv_std": fold_rmse.std(),
                        **{f"fold{i}": r for i, r in enumerate(fold_rmse)},
                        "seconds": time.time() - start})
        print(f"  {params}  CV RMSE {fold_rmse.mean():,.0f}", flush=True)
    return pd.DataFrame(results).sort_values("cv_rmse", ignore_index=True)


def tree_count_curve(training_set, folds, feature_set, params, tree_counts):
    """Mean CV RMSE as trees are added (one forest per fold, grown with warm_start)."""
    curves = []
    for fit_idx, val_idx in folds:
        fit_df, val_df = training_set.iloc[fit_idx], training_set.iloc[val_idx]
        columns = fit_columns(fit_df, feature_set)
        X_fit, y_fit = build_features(fit_df, columns, feature_set)
        X_val, y_val = build_features(val_df, columns, feature_set)
        model = RandomForestRegressor(warm_start=True, n_jobs=-1, random_state=SEED, **params)
        curve = []
        for n in tree_counts:
            model.set_params(n_estimators=n)
            model.fit(X_fit, y_fit)
            curve.append(rmse(y_val, model.predict(X_val)))
        curves.append(curve)
    return pd.DataFrame({"n_estimators": tree_counts, "cv_rmse": np.mean(curves, axis=0)})


def grouped_importance(model, columns, feature_set="inst"):
    # Sum one-hot importances back to the original feature they came from
    categorical, _ = xg.resolve_features(feature_set)
    importance = pd.Series(model.feature_importances_, index=columns)
    groups = [next((f for f in categorical if c.startswith(f + "_")), c) for c in columns]
    return importance.groupby(groups).sum().sort_values(ascending=False)


def save_dev_predictions(dev_df, preds, path):
    out = dev_df[["UNITID", "INSTNM", "CIPCODE", "CIPDESC", "CONTROL", TARGET]].copy()
    out["prediction"] = preds
    out["error"] = out["prediction"] - out[TARGET]
    out["abs_error"] = out["error"].abs()
    out.sort_values("abs_error", ascending=False).to_csv(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=list(xg.FEATURE_SETS), default="inst",
                        help="feature set (default: inst, same as the final XGBoost model)")
    args = parser.parse_args()
    fs = args.features

    training_set, tuning_set, testing_set = load_unified()
    # Same folds as xgb_feature_groups.py / xgb_log_target.py, so per-fold results can be paired
    folds = list(GroupKFold(n_splits=N_FOLDS).split(training_set, groups=training_set["OPEID6"]))
    print(f"{len(fit_columns(training_set, fs))} features after one-hot encoding ({fs})")

    # Step 1: hyperparameter search scored by grouped 5-fold CV on train
    grid = {
        "max_features": [0.05, 0.1, 0.2, 0.33, 0.5, 1.0],
        "min_samples_leaf": [1, 2, 3, 5, 10],
    }
    print("\nGrid search (grouped 5-fold CV, 200 trees)")
    results = tune(training_set, folds, fs, grid)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / f"rf_cv_tuning_{fs}.csv", index=False)
    print("\nTop 10 configurations by CV RMSE")
    print(results.head(10)[list(grid) + ["cv_rmse", "cv_std", "seconds"]].to_string(
        index=False, formatters={"cv_rmse": "{:,.0f}".format, "cv_std": "{:,.0f}".format,
                                 "seconds": "{:.0f}".format}))

    # Step 2: how many trees are enough for the best configuration
    best_params = {k: results.iloc[0][k] for k in grid}
    best_params["min_samples_leaf"] = int(best_params["min_samples_leaf"])
    curve = tree_count_curve(training_set, folds, fs, best_params, [25, 50, 100, 200, 300, 500, 800])
    curve.to_csv(RESULTS_DIR / "rf_tree_count.csv", index=False)
    print("\nCV RMSE by number of trees")
    print(curve.to_string(index=False, formatters={"cv_rmse": "{:,.0f}".format}))

    # Step 3: CV and dev score of the best configuration with 500 trees
    final_cv = cross_validate(training_set, folds, fs, best_params, 500)
    columns = fit_columns(training_set, fs)
    X_train, y_train = build_features(training_set, columns, fs)
    X_dev, y_dev = build_features(tuning_set, columns, fs)
    best_model = train_model(X_train, y_train, n_estimators=500, **best_params)
    dev_preds = best_model.predict(X_dev)
    print(f"\nBest model {best_params}, 500 trees")
    print(f"  Train RMSE: {rmse(y_train, best_model.predict(X_train)):,.0f}")
    print(f"  OOB RMSE:   {rmse(y_train, best_model.oob_prediction_):,.0f}  (row-level; optimistic, see tune())")
    print(f"  CV RMSE:    {final_cv.mean():,.0f}  per fold: {np.round(final_cv).astype(int).tolist()}")
    print(f"  Dev RMSE:   {rmse(y_dev, dev_preds):,.0f}")
    print(f"  Dev MAE:    {mae(y_dev, dev_preds):,.0f}")

    print("\nFeature importance (mean decrease in impurity, one-hot columns summed per feature), top 15")
    print(grouped_importance(best_model, X_train.columns, fs).head(15).round(3).to_string())

    save_dev_predictions(tuning_set, dev_preds, RESULTS_DIR / f"rf_dev_predictions_{fs}.csv")
    print(f"\nSaved tuning results, tree-count curve and dev predictions to {RESULTS_DIR}")
