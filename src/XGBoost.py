import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from data import load_data
from evaluate import rmse


TARGET = "EARN_MDN_4YR"
CATEGORICAL_FEATURES = ["CIPCODE", "CONTROL", "DISTANCE"]
NUMERIC_FEATURES = ["MAIN", "IPEDSCOUNT1", "IPEDSCOUNT2", "DEBT_ALL_STGP_ANY_MDN"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
SEED = 82
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def fit_categories(train_df):
    # Category lists come from the training set only, so codes mean the same thing in every split
    return {col: sorted(train_df[col].unique()) for col in CATEGORICAL_FEATURES}


def build_features(df, categories):
    X = df[FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        # Values not seen in training become NaN, which XGBoost handles natively
        X[col] = pd.Categorical(X[col], categories=categories[col])
    y = df[TARGET].to_numpy(dtype=float)
    return X, y


def train_model(X_train, y_train, X_dev, y_dev, **params):
    model = XGBRegressor(
        enable_categorical=True,
        tree_method="hist",
        early_stopping_rounds=50,
        eval_metric="rmse",
        random_state=SEED,
        **params,
    )
    model.fit(X_train, y_train, eval_set=[(X_dev, y_dev)], verbose=False)
    return model


def tune(X_train, y_train, X_dev, y_dev, grid):
    results = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values))
        model = train_model(X_train, y_train, X_dev, y_dev, n_estimators=2000, **params)
        results.append({
            **params,
            "best_iteration": model.best_iteration,
            "train_rmse": rmse(y_train, model.predict(X_train)),
            "dev_rmse": rmse(y_dev, model.predict(X_dev)),
        })
    return pd.DataFrame(results).sort_values("dev_rmse", ignore_index=True)


def save_dev_predictions(dev_df, preds, path):
    out = dev_df[["UNITID", "INSTNM", "CIPCODE", "CIPDESC", "CONTROL", TARGET]].copy()
    out["prediction"] = preds
    out["error"] = out["prediction"] - out[TARGET]
    out["abs_error"] = out["error"].abs()
    out.sort_values("abs_error", ascending=False).to_csv(path, index=False)


if __name__ == "__main__":
    training_set, tuning_set, testing_set = load_data()

    categories = fit_categories(training_set)
    X_train, y_train = build_features(training_set, categories)
    X_dev, y_dev = build_features(tuning_set, categories)

    # Step 1: a single model with reasonable defaults
    model = train_model(X_train, y_train, X_dev, y_dev,
                        n_estimators=2000, learning_rate=0.05, max_depth=6)
    print("Default model")
    print(f"  Best iteration: {model.best_iteration}")
    print(f"  Train RMSE: {rmse(y_train, model.predict(X_train)):,.0f}")
    print(f"  Dev RMSE:   {rmse(y_dev, model.predict(X_dev)):,.0f}")

    # Step 2: hyperparameter search on the dev set
    grid = {
        "max_depth": [3, 4, 6, 8],
        "learning_rate": [0.03, 0.1],
        "min_child_weight": [1, 5, 10],
        "subsample": [0.8, 1.0],
    }
    results = tune(X_train, y_train, X_dev, y_dev, grid)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "xgb_tuning.csv", index=False)
    print("\nTop 10 configurations by dev RMSE")
    print(results.head(10).to_string(index=False))

    # Step 3: refit the best configuration, then report feature importance and save dev predictions
    best_params = results.iloc[0][list(grid)].to_dict()
    best_params["max_depth"] = int(best_params["max_depth"])
    best_model = train_model(X_train, y_train, X_dev, y_dev, n_estimators=2000, **best_params)
    dev_preds = best_model.predict(X_dev)
    print(f"\nBest model {best_params}")
    print(f"  Train RMSE: {rmse(y_train, best_model.predict(X_train)):,.0f}")
    print(f"  Dev RMSE:   {rmse(y_dev, dev_preds):,.0f}")

    importance = pd.Series(best_model.get_booster().get_score(importance_type="gain"))
    print("\nFeature importance (gain)")
    print((importance / importance.sum()).sort_values(ascending=False).round(3).to_string())

    save_dev_predictions(tuning_set, dev_preds, RESULTS_DIR / "xgb_dev_predictions.csv")
    print(f"\nSaved tuning results and dev predictions to {RESULTS_DIR}")
