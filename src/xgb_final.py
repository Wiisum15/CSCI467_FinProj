"""Final XGBoost model (locked configuration) vs. baselines, on the unified grouped split.

Config chosen with grouped 5-fold CV on train (see xgb_feature_groups.py, xgb_constraints.py,
xgb_log_target.py): `inst` features (incl. CIP family), squared error on dollars, depth 6,
min_child_weight 20, colsample_bytree 1.0, subsample 0.8, learning rate 0.03, 900 trees.

Run:
  python src/xgb_final.py                # evaluate on dev
  python src/xgb_final.py --split test   # ONE-TIME final evaluation; do not tune after running this
Output: results/xgb_final_<split>_predictions.csv, results/xgb_final_<split>_summary.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import baseline
import XGBoost as xg
from data import load_unified
from evaluate import mae, rmse


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
TARGET = xg.TARGET
FINAL_FEATURES = "inst"
FINAL_PARAMS = {"learning_rate": 0.03, "subsample": 0.8, "max_depth": 6, "min_child_weight": 20,
                "colsample_bytree": 1.0, "n_estimators": 900}


def metrics(y, pred):
    err = pred - y
    return {"rmse": rmse(y, pred), "mae": mae(y, pred), "median_ae": np.median(np.abs(err)),
            "r2": 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)}


def fit_xgb(feature_set, training_set, eval_set):
    (X_train, y_train), (X_eval, _) = xg.prepare(feature_set, training_set, eval_set)
    model = xg.train_model(X_train, y_train, **FINAL_PARAMS)
    return model, model.predict(X_eval)


def breakdown(df, by, min_rows=0):
    g = df.groupby(by, observed=True)
    out = pd.DataFrame({"rows": g.size(), "rmse": g["error"].apply(lambda e: np.sqrt(np.mean(e ** 2))),
                        "mean_error": g["error"].mean()})
    return out[out["rows"] >= min_rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()

    training_set, tuning_set, testing_set = load_unified()
    eval_set = tuning_set if args.split == "dev" else testing_set
    if args.split == "test":
        print("*** Evaluating on TEST. This should happen once, after all model choices are final. ***\n")
    y = eval_set[TARGET].to_numpy(dtype=float)

    # Baselines and earlier models, all trained on the same training rows
    overall = baseline.fit_mean(training_set)
    major = baseline.fit_mean_major(training_set)
    preds = {
        "Overall mean": baseline.predict_maj(eval_set, overall),
        "Major mean": baseline.predict_mean_major(eval_set, major, overall),
        "XGBoost, midterm features": fit_xgb("midterm", training_set, eval_set)[1],
    }
    model, preds["XGBoost, final"] = fit_xgb(FINAL_FEATURES, training_set, eval_set)

    summary = pd.DataFrame({name: metrics(y, p) for name, p in preds.items()}).T
    summary["rmse_vs_major_mean"] = summary["rmse"] / summary.loc["Major mean", "rmse"] - 1
    print(f"Results on {args.split} ({len(eval_set):,} programs)")
    print(summary.to_string(formatters={"rmse": "${:,.0f}".format, "mae": "${:,.0f}".format,
                                        "median_ae": "${:,.0f}".format, "r2": "{:.3f}".format,
                                        "rmse_vs_major_mean": "{:+.0%}".format}))

    # Per-program predictions for error analysis
    out = eval_set[["UNITID", "INSTNM", "CIPCODE", "CIPDESC", "CONTROL", "INST_STABBR", "IPEDSCOUNT1",
                    TARGET]].copy()
    out["prediction"] = preds["XGBoost, final"]
    out["error"] = out["prediction"] - out[TARGET]
    out["abs_error"] = out["error"].abs()
    out["pct_error"] = out["error"] / out[TARGET]
    out["CIP_FAMILY"] = out["CIPCODE"].str[:2]

    print("\nBy institution type")
    print(breakdown(out, "CONTROL").to_string(float_format="{:,.0f}".format))
    fam_names = out.groupby("CIP_FAMILY")["CIPDESC"].agg(lambda s: s.mode()[0])
    fam = breakdown(out, "CIP_FAMILY", min_rows=60).sort_values("rmse")
    fam.insert(0, "example major", fam.index.map(fam_names).str[:35])
    print("\nBy major family (>= 60 programs), easiest to hardest")
    print(fam.to_string(float_format="{:,.0f}".format))

    out["predicted_quintile"] = pd.qcut(out["prediction"], 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    print("\nCalibration: by predicted-earnings quintile")
    print(breakdown(out, "predicted_quintile").to_string(float_format="{:,.0f}".format))

    within = (out["pct_error"].abs() <= 0.10).mean()
    top5 = out["abs_error"].quantile(0.95)
    share = (out.loc[out["abs_error"] >= top5, "error"] ** 2).sum() / (out["error"] ** 2).sum()
    print(f"\nWithin 10% of actual: {within:.0%}.  Worst 5% of predictions = {share:.0%} of squared error.")

    print("\nLargest errors")
    worst = out.sort_values("abs_error", ascending=False).head(12)
    print(worst[["INSTNM", "CIPDESC", TARGET, "prediction", "error"]].to_string(
        index=False, formatters={TARGET: "${:,.0f}".format, "prediction": "${:,.0f}".format,
                                 "error": "{:+,.0f}".format}))

    importance = pd.Series(model.get_booster().get_score(importance_type="gain"))
    print("\nTop 10 features by gain (relative; correlated features share credit)")
    print((importance / importance.sum()).sort_values(ascending=False).head(10).round(3).to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / f"xgb_final_{args.split}_summary.csv")
    out.sort_values("abs_error", ascending=False).to_csv(
        RESULTS_DIR / f"xgb_final_{args.split}_predictions.csv", index=False)
    print(f"\nSaved predictions and summary to {RESULTS_DIR}")
