"""XGBoost on the unified program x institution data (final report).

Run: python src/XGBoost.py [--features {midterm,midterm_cip,inst_nofamily,inst,inst_outcome}]

Feature sets (for the ablation table), all on the new grouped split:
  midterm       the 7 midterm features
  midterm_cip   + 2-digit CIP family
  inst_nofamily institution features without CIP family (isolates CIP_FAMILY's effect)
  inst          + institution features (selectivity, location, cost, student body, Carnegie class)
  inst_outcome  + institution-wide retention/completion (RET_FT4, C150_4). These are published
                before enrollment, but they are outcome-like, so they are kept separate.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

from data import load_unified
from evaluate import mae, rmse


TARGET = "EARN_MDN_4YR"
SEED = 82
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# ---- Feature definitions -------------------------------------------------------------------
# Program-level (Field-of-Study file). CIP_FAMILY is derived from CIPCODE in build_features.
PROGRAM_CATEGORICAL = ["CIPCODE", "CIP_FAMILY", "CONTROL", "DISTANCE"]
PROGRAM_NUMERIC = ["MAIN", "IPEDSCOUNT1", "IPEDSCOUNT2", "DEBT_ALL_STGP_ANY_MDN"]

# Institution-level codes with no meaningful order (e.g. LOCALE 11 = large city, 43 = remote rural)
INST_CATEGORICAL = [
    "INST_STABBR", "INST_REGION", "INST_LOCALE",
    "INST_CCBASIC", "INST_CCSIZSET", "INST_CCUGPROF",
    "INST_RELAFFIL", "INST_PREDDEG", "INST_HIGHDEG", "INST_OPENADMP",
]
INST_NUMERIC = [
    "INST_MATCHED", "INST_HBCU", "INST_MENONLY", "INST_WOMENONLY", "INST_DISTANCEONLY",
    "INST_LATITUDE", "INST_LONGITUDE", "INST_NUMBRANCH",
    # selectivity
    "INST_ADM_RATE", "INST_SAT_AVG", "INST_SATVR25", "INST_SATVR75", "INST_SATMT25", "INST_SATMT75",
    "INST_ACTCMMID",
    # size and student body
    "INST_UGDS", "INST_PPTUG_EF", "INST_UGDS_WOMEN", "INST_UGDS_WHITE", "INST_UGDS_BLACK",
    "INST_UGDS_HISP", "INST_UGDS_ASIAN", "INST_UG25ABV", "INST_AGE_ENTRY", "INST_FIRST_GEN",
    "INST_PCTPELL", "INST_PCTFLOAN", "INST_MD_FAMINC",
    # cost and resources
    "INST_TUITIONFEE_IN", "INST_TUITIONFEE_OUT", "INST_COSTT4_A", "INST_NPT4", "INST_AVGFACSAL",
    "INST_PFTFAC", "INST_INEXPFTE", "INST_TUITFTE", "INST_STUFACR", "INST_ENDOWBEGIN",
]
INST_OUTCOME_LIKE = ["INST_RET_FT4", "INST_C150_4"]

MIDTERM_CATEGORICAL = ["CIPCODE", "CONTROL", "DISTANCE"]

FEATURE_SETS = {
    "midterm": (MIDTERM_CATEGORICAL, PROGRAM_NUMERIC),
    "midterm_cip": (PROGRAM_CATEGORICAL, PROGRAM_NUMERIC),
    "inst_nofamily": (MIDTERM_CATEGORICAL + INST_CATEGORICAL, PROGRAM_NUMERIC + INST_NUMERIC),
    "inst": (PROGRAM_CATEGORICAL + INST_CATEGORICAL, PROGRAM_NUMERIC + INST_NUMERIC),
    "inst_outcome": (PROGRAM_CATEGORICAL + INST_CATEGORICAL,
                     PROGRAM_NUMERIC + INST_NUMERIC + INST_OUTCOME_LIKE),
}


def resolve_features(feature_set):
    """A feature set is either a name in FEATURE_SETS or a (categorical, numeric) tuple of column lists."""
    return FEATURE_SETS[feature_set] if isinstance(feature_set, str) else feature_set


def add_derived(df):
    df = df.copy()
    # 2-digit CIP family, e.g. "1107" (Computer Science) -> "11" (Computer & Information Sciences).
    # Lets rare majors share information with related majors.
    df["CIP_FAMILY"] = df["CIPCODE"].str[:2]
    # Institution codes are read as floats (NaN forces float dtype); XGBoost needs integer or
    # string categories, so cast to nullable integers.
    for col in INST_CATEGORICAL:
        if col in df and pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype("Int64")
    return df


def fit_categories(train_df, categorical):
    # Category lists come from the training set only, so codes mean the same thing in every split
    train_df = add_derived(train_df)
    return {col: sorted(train_df[col].dropna().unique()) for col in categorical}


def build_features(df, categories, feature_set="inst"):
    categorical, numeric = resolve_features(feature_set)
    df = add_derived(df)
    X = df[categorical + numeric].copy()
    for col in categorical:
        # Values not seen in training (or missing) become NaN, which XGBoost handles natively
        X[col] = pd.Categorical(X[col], categories=categories[col])
    y = df[TARGET].to_numpy(dtype=float)
    return X, y


def train_model(X_train, y_train, X_es=None, y_es=None, **params):
    """Fit XGBoost. If an early-stopping set is given, stop once its RMSE hasn't improved for 50 rounds."""
    early_stopping = X_es is not None
    model = XGBRegressor(
        enable_categorical=True,
        tree_method="hist",
        early_stopping_rounds=50 if early_stopping else None,
        eval_metric="rmse",
        random_state=SEED,
        **params,
    )
    if early_stopping:
        model.fit(X_train, y_train, eval_set=[(X_es, y_es)], verbose=False)
    else:
        model.fit(X_train, y_train, verbose=False)
    return model


def split_early_stopping(training_set, frac=0.15, seed=SEED):
    """Hold out ~frac of the training *institutions* (grouped by OPEID6) for early stopping.

    Grouped for the same reason as the main split: programs from one school share an institution
    fingerprint, so a row-level holdout would make early stopping too optimistic. This keeps the
    dev set out of model fitting entirely; dev is only used to compare configurations.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    fit_idx, es_idx = next(splitter.split(training_set, groups=training_set["OPEID6"]))
    return training_set.iloc[fit_idx].reset_index(drop=True), training_set.iloc[es_idx].reset_index(drop=True)


def tune(fit, es, dev, grid, fixed_params):
    """Grid search. Each config: train on fit, early-stop on es, score on dev."""
    (X_fit, y_fit), (X_es, y_es), (X_dev, y_dev) = fit, es, dev
    results = []
    keys = list(grid)
    for values in itertools.product(*grid.values()):
        params = dict(zip(keys, values))
        model = train_model(X_fit, y_fit, X_es, y_es, **fixed_params, **params)
        results.append({
            **params,
            "best_iteration": model.best_iteration,
            "train_rmse": rmse(y_fit, model.predict(X_fit)),
            "es_rmse": rmse(y_es, model.predict(X_es)),
            "dev_rmse": rmse(y_dev, model.predict(X_dev)),
        })
    return pd.DataFrame(results).sort_values("dev_rmse", ignore_index=True)


def save_dev_predictions(dev_df, preds, path):
    out = dev_df[["UNITID", "INSTNM", "CIPCODE", "CIPDESC", "CONTROL", TARGET]].copy()
    out["prediction"] = preds
    out["error"] = out["prediction"] - out[TARGET]
    out["abs_error"] = out["error"].abs()
    out.sort_values("abs_error", ascending=False).to_csv(path, index=False)


def prepare(feature_set, train_df, *other_dfs):
    """Build (X, y) for train_df and each other df. Category lists come from train_df only."""
    categorical, _ = resolve_features(feature_set)
    categories = fit_categories(train_df, categorical)
    return [build_features(df, categories, feature_set) for df in (train_df, *other_dfs)]


DEFAULT_PARAMS = {"n_estimators": 2000, "learning_rate": 0.05, "max_depth": 6}
# Held fixed during the regularization search
FIXED_PARAMS = {"n_estimators": 2000, "learning_rate": 0.03, "subsample": 0.8}
GRID = {
    "max_depth": [4, 6, 8, 10],
    "min_child_weight": [1, 5, 10, 20, 50],   # = minimum rows per leaf for squared error
    "colsample_bytree": [0.3, 0.5, 0.7, 1.0],
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", choices=list(FEATURE_SETS), default="inst",
                        help="feature set to tune on (default: inst)")
    args = parser.parse_args()

    training_set, tuning_set, testing_set = load_unified()
    fit_set, es_set = split_early_stopping(training_set)
    print(f"Train {len(training_set):,} rows -> fit {len(fit_set):,} + early-stopping {len(es_set):,}; "
          f"dev {len(tuning_set):,}")
    RESULTS_DIR.mkdir(exist_ok=True)

    # Step 1: ablation with fixed default hyperparameters, one row per feature set
    print("\nFeature-set ablation (default hyperparameters)")
    ablation = []
    for name in FEATURE_SETS:
        fit, es, dev = prepare(name, fit_set, es_set, tuning_set)
        model = train_model(*fit, *es, **DEFAULT_PARAMS)
        ablation.append({
            "features": name,
            "n_features": fit[0].shape[1],
            "best_iteration": model.best_iteration,
            "train_rmse": rmse(fit[1], model.predict(fit[0])),
            "dev_rmse": rmse(dev[1], model.predict(dev[0])),
            "dev_mae": mae(dev[1], model.predict(dev[0])),
        })
    ablation = pd.DataFrame(ablation)
    ablation.to_csv(RESULTS_DIR / "xgb_feature_ablation.csv", index=False)
    print(ablation.to_string(index=False, float_format="{:,.0f}".format))

    # Step 2: regularization search (depth, min rows per leaf, feature subsampling)
    fit, es, dev = prepare(args.features, fit_set, es_set, tuning_set)
    results = tune(fit, es, dev, GRID, FIXED_PARAMS)
    results.to_csv(RESULTS_DIR / f"xgb_tuning_{args.features}.csv", index=False)
    n_configs = len(results)
    print(f"\nTop 10 of {n_configs} configurations by dev RMSE ({args.features} features)")
    rmse_cols = ["train_rmse", "es_rmse", "dev_rmse"]
    print(results.head(10).to_string(index=False, formatters={c: "{:,.0f}".format for c in rmse_cols}))

    # Best achievable dev RMSE at each value of each knob (minimum over the other knobs)
    for knob in GRID:
        print(f"\nBest dev RMSE by {knob}")
        print(results.groupby(knob)["dev_rmse"].min().map("{:,.0f}".format).to_string())

    # Step 3: refit the best config on the full training set (fit + early-stopping rows),
    # using the number of trees early stopping found.
    best_params = results.iloc[0][list(GRID)].to_dict()
    best_params["max_depth"] = int(best_params["max_depth"])
    best_params["min_child_weight"] = int(best_params["min_child_weight"])
    n_trees = int(results.iloc[0]["best_iteration"]) + 1
    train, dev = prepare(args.features, training_set, tuning_set)
    best_model = train_model(*train, **{**FIXED_PARAMS, "n_estimators": n_trees}, **best_params)
    dev_preds = best_model.predict(dev[0])
    print(f"\nBest model {best_params}, {n_trees} trees, refit on full train")
    print(f"  Train RMSE: {rmse(train[1], best_model.predict(train[0])):,.0f}")
    print(f"  Dev RMSE:   {rmse(dev[1], dev_preds):,.0f}")
    print(f"  Dev MAE:    {mae(dev[1], dev_preds):,.0f}")

    importance = pd.Series(best_model.get_booster().get_score(importance_type="gain"))
    print("\nFeature importance (gain), top 20")
    print((importance / importance.sum()).sort_values(ascending=False).head(20).round(3).to_string())

    save_dev_predictions(tuning_set, dev_preds, RESULTS_DIR / f"xgb_dev_predictions_{args.features}.csv")
    print(f"\nSaved results to {RESULTS_DIR}")
