"""Target transform experiments for XGBoost, scored in dollars with grouped 5-fold CV.

Variants:
  dollars       squared error on EARN_MDN_4YR (baseline)
  log           squared error on log(earnings), prediction = exp(f(x))
  log + smear   as above, times Duan's smearing factor mean(exp(train residuals in log space)).
                exp(E[log y]) underestimates E[y] for a skewed target; smearing rescales it.
  gamma         reg:gamma objective: log link internally, but fits the mean of y directly,
                so no retransformation correction is needed.

All RMSE/MAE are computed in dollars. The number of trees is chosen per variant from the
mean CV curve, as in xgb_feature_groups.py.

Run: python src/xgb_log_target.py
Output: results/xgb_log_target.csv, results/xgb_log_target_quintiles.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import XGBoost as xg
from data import load_unified
from evaluate import mae, rmse
from xgb_feature_groups import MAX_TREES, N_FOLDS, PARAMS


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FEATURE_SET = "inst"
CHECKPOINTS = list(range(50, MAX_TREES + 1, 50))

VARIANTS = {
    "dollars": {"log": False, "smear": False, "params": {}},
    "log": {"log": True, "smear": False, "params": {}},
    "log + smear": {"log": True, "smear": True, "params": {}},
    "gamma": {"log": False, "smear": False, "params": {"objective": "reg:gamma"}},
}


def fit(variant, X_train, y_train, n_trees):
    spec = VARIANTS[variant]
    target = np.log(y_train) if spec["log"] else y_train
    return xg.train_model(X_train, target, n_estimators=n_trees, **{**PARAMS, **spec["params"]})


def predict_dollars(variant, model, X, n_trees, X_train=None, y_train=None):
    """Predictions in dollars using the first n_trees trees."""
    spec = VARIANTS[variant]
    raw = model.predict(X, iteration_range=(0, n_trees))
    if not spec["log"]:
        return raw                      # dollars, or gamma (predict already returns the mean in dollars)
    pred = np.exp(raw)
    if spec["smear"]:
        train_resid = np.log(y_train) - model.predict(X_train, iteration_range=(0, n_trees))
        pred *= np.mean(np.exp(train_resid))
    return pred


def cross_validate(variant, training_set, folds):
    rmse_curves, mae_curves = [], []
    for fit_idx, val_idx in folds:
        (X_fit, y_fit), (X_val, y_val) = xg.prepare(FEATURE_SET, training_set.iloc[fit_idx],
                                                    training_set.iloc[val_idx])
        model = fit(variant, X_fit, y_fit, MAX_TREES)
        preds = [predict_dollars(variant, model, X_val, t, X_fit, y_fit) for t in CHECKPOINTS]
        rmse_curves.append([rmse(y_val, p) for p in preds])
        mae_curves.append([mae(y_val, p) for p in preds])
    rmse_curves, mae_curves = np.array(rmse_curves), np.array(mae_curves)
    best = rmse_curves.mean(axis=0).argmin()
    return rmse_curves[:, best], mae_curves[:, best], CHECKPOINTS[best]


if __name__ == "__main__":
    training_set, tuning_set, _ = load_unified()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(training_set, groups=training_set["OPEID6"]))
    (X_train, y_train), (X_dev, y_dev) = xg.prepare(FEATURE_SET, training_set, tuning_set)
    quintile = pd.qcut(y_dev, 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])

    rows, quintile_rows = [], []
    for variant in VARIANTS:
        fold_rmse, fold_mae, n_trees = cross_validate(variant, training_set, folds)
        if not rows:
            base_folds = fold_rmse
        diff = fold_rmse - base_folds

        model = fit(variant, X_train, y_train, n_trees)
        dev_pred = predict_dollars(variant, model, X_dev, n_trees, X_train, y_train)
        err = dev_pred - y_dev
        rows.append({"variant": variant, "n_trees": n_trees,
                     "cv_rmse": fold_rmse.mean(), "cv_mae": fold_mae.mean(), "cv_change": diff.mean(),
                     "cv_change_se": diff.std(ddof=1) / np.sqrt(N_FOLDS) if rows else 0.0,
                     "folds_better": int((diff < 0).sum()),
                     "dev_rmse": rmse(y_dev, dev_pred), "dev_mae": mae(y_dev, dev_pred),
                     "dev_mean_error": err.mean()})
        by_q = pd.DataFrame({"q": quintile, "err": err}).groupby("q", observed=True)["err"]
        quintile_rows.append(pd.DataFrame({"variant": variant, "quintile": by_q.mean().index,
                                           "mean_error": by_q.mean().values,
                                           "rmse": by_q.apply(lambda e: np.sqrt(np.mean(e ** 2))).values}))
        print(f"{variant:12s} CV RMSE {fold_rmse.mean():,.0f} ({diff.mean():+,.0f})  "
              f"dev RMSE {rows[-1]['dev_rmse']:,.0f}", flush=True)

    results = pd.DataFrame(rows)
    quintiles = pd.concat(quintile_rows, ignore_index=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "xgb_log_target.csv", index=False)
    quintiles.to_csv(RESULTS_DIR / "xgb_log_target_quintiles.csv", index=False)

    fmt = {c: "{:,.0f}".format for c in ["cv_rmse", "cv_mae", "cv_change_se", "dev_rmse", "dev_mae"]}
    fmt.update({c: "{:+,.0f}".format for c in ["cv_change", "dev_mean_error"]})
    print("\nNegative cv_change = better than dollars. dev_mean_error > 0 = overpredicts on average.")
    print(results.to_string(index=False, formatters=fmt))
    print("\nDev mean error by actual-earnings quintile (negative = underpredicts)")
    print(quintiles.pivot(index="quintile", columns="variant", values="mean_error")[list(VARIANTS)]
          .to_string(float_format="{:+,.0f}".format))
    print("\nDev RMSE by quintile")
    print(quintiles.pivot(index="quintile", columns="variant", values="rmse")[list(VARIANTS)]
          .to_string(float_format="{:,.0f}".format))
