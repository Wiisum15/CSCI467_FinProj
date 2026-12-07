import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from data import load_data
from evaluate import mae, rmse


TARGET = "EARN_MDN_4YR"
CATEGORICAL_FEATURES = ["CIPCODE", "CONTROL", "DISTANCE"]
NUMERIC_FEATURES = ["MAIN", "IPEDSCOUNT1", "IPEDSCOUNT2", "DEBT_ALL_STGP_ANY_MDN"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
SEED = 82
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def fit_columns(train_df):
    # One-hot column layout comes from the training set only
    return build_features(train_df)[0].columns


def build_features(df, columns=None):
    # Trees need no scaling, so numeric features are passed through unchanged.
    # Categorical features are one-hot encoded; when columns is given, they are aligned to it,
    # so categories unseen in training (e.g. new majors) get all-zero indicators.
    X = df[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype(str)
    X = pd.get_dummies(X, columns=CATEGORICAL_FEATURES, dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    y = df[TARGET].to_numpy(dtype=float)
    return X, y


def train_model(X_train, y_train, n_estimators=500, **params):
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        oob_score=True,
        n_jobs=-1,
        random_state=SEED,
        **params,
    )
    model.fit(X_train, y_train)
    return model


def tune(X_train, y_train, X_dev, y_dev, grid, n_estimators=300):
    results = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values))
        start = time.time()
        model = train_model(X_train, y_train, n_estimators=n_estimators, **params)
        dev_pred = model.predict(X_dev)
        results.append({
            **params,
            "train_rmse": rmse(y_train, model.predict(X_train)),
            "oob_rmse": rmse(y_train, model.oob_prediction_),
            "dev_rmse": rmse(y_dev, dev_pred),
            "dev_mae": mae(y_dev, dev_pred),
            "seconds": time.time() - start,
        })
        print(f"  {params}  dev RMSE {results[-1]['dev_rmse']:,.0f}")
    return pd.DataFrame(results).sort_values("dev_rmse", ignore_index=True)


def tree_count_curve(X_train, y_train, X_dev, y_dev, params, tree_counts):
    # Dev RMSE as trees are added, reusing the same forest via warm_start
    model = RandomForestRegressor(warm_start=True, n_jobs=-1, random_state=SEED, **params)
    rows = []
    for n in tree_counts:
        model.set_params(n_estimators=n)
        model.fit(X_train, y_train)
        rows.append({"n_estimators": n, "dev_rmse": rmse(y_dev, model.predict(X_dev))})
    return pd.DataFrame(rows)


def grouped_importance(model, columns):
    # Sum one-hot importances back to the original feature they came from
    importance = pd.Series(model.feature_importances_, index=columns)
    groups = [next((f for f in CATEGORICAL_FEATURES if c.startswith(f + "_")), c) for c in columns]
    return importance.groupby(groups).sum().sort_values(ascending=False)


def save_dev_predictions(dev_df, preds, path):
    out = dev_df[["UNITID", "INSTNM", "CIPCODE", "CIPDESC", "CONTROL", TARGET]].copy()
    out["prediction"] = preds
    out["error"] = out["prediction"] - out[TARGET]
    out["abs_error"] = out["error"].abs()
    out.sort_values("abs_error", ascending=False).to_csv(path, index=False)


if __name__ == "__main__":
    training_set, tuning_set, testing_set = load_data()

    columns = fit_columns(training_set)
    X_train, y_train = build_features(training_set, columns)
    X_dev, y_dev = build_features(tuning_set, columns)
    print(f"{X_train.shape[1]} features after one-hot encoding")

    # Step 1: a single forest with scikit-learn defaults (fully grown trees, all features per split)
    model = train_model(X_train, y_train, n_estimators=300)
    print("Default model")
    print(f"  Train RMSE: {rmse(y_train, model.predict(X_train)):,.0f}")
    print(f"  OOB RMSE:   {rmse(y_train, model.oob_prediction_):,.0f}")
    print(f"  Dev RMSE:   {rmse(y_dev, model.predict(X_dev)):,.0f}")

    # Step 2: hyperparameter search on the dev set
    grid = {
        "max_features": [0.05, 0.1, 0.2, 0.33, 0.5, 1.0],
        "min_samples_leaf": [1, 2, 3, 5, 10],
        "max_depth": [None, 20],
    }
    print("\nGrid search")
    results = tune(X_train, y_train, X_dev, y_dev, grid)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "rf_tuning.csv", index=False)
    print("\nTop 10 configurations by dev RMSE")
    print(results.head(10).to_string(index=False))

    # Step 3: how many trees are enough for the best configuration
    best_params = {k: results.iloc[0][k] for k in grid}
    best_params["min_samples_leaf"] = int(best_params["min_samples_leaf"])
    if pd.isna(best_params["max_depth"]):
        best_params["max_depth"] = None
    else:
        best_params["max_depth"] = int(best_params["max_depth"])
    curve = tree_count_curve(X_train, y_train, X_dev, y_dev, best_params, [25, 50, 100, 200, 300, 500, 800])
    curve.to_csv(RESULTS_DIR / "rf_tree_count.csv", index=False)
    print("\nDev RMSE by number of trees")
    print(curve.to_string(index=False))

    # Step 4: refit the best configuration, then report feature importance and save dev predictions
    best_model = train_model(X_train, y_train, n_estimators=500, **best_params)
    dev_preds = best_model.predict(X_dev)
    print(f"\nBest model {best_params}, 500 trees")
    print(f"  Train RMSE: {rmse(y_train, best_model.predict(X_train)):,.0f}")
    print(f"  OOB RMSE:   {rmse(y_train, best_model.oob_prediction_):,.0f}")
    print(f"  Dev RMSE:   {rmse(y_dev, dev_preds):,.0f}")
    print(f"  Dev MAE:    {mae(y_dev, dev_preds):,.0f}")

    print("\nFeature importance (mean decrease in impurity, one-hot columns summed per feature)")
    print(grouped_importance(best_model, X_train.columns).round(3).to_string())

    save_dev_predictions(tuning_set, dev_preds, RESULTS_DIR / "rf_dev_predictions.csv")
    print(f"\nSaved tuning results, tree-count curve and dev predictions to {RESULTS_DIR}")
