"""Drop-group feature ablation for XGBoost, scored with grouped 5-fold cross-validation.

For each group of related features, remove the whole group and measure how RMSE changes.
Groups (not single features) because correlated features stand in for each other: dropping one
SAT column changes nothing while the other five remain.

Scoring:
  - CV: 5 folds over the training set, grouped by OPEID6 so no institution spans folds. The number
    of trees is chosen per feature set as the iteration with the lowest mean CV RMSE (as xgb.cv does).
  - Dev: refit on the full training set with that many trees and score on dev, for reference.

Run: python src/xgb_feature_groups.py
Output: results/xgb_feature_groups.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import XGBoost as xg
from data import load_unified
from evaluate import rmse


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
N_FOLDS = 5
MAX_TREES = 1500

# Best configuration from the regularization search in XGBoost.py (results/xgb_tuning_inst.csv)
PARAMS = {"learning_rate": 0.03, "subsample": 0.8, "max_depth": 6, "min_child_weight": 20,
          "colsample_bytree": 1.0}

BASE_CATEGORICAL, BASE_NUMERIC = xg.FEATURE_SETS["inst"]

# Feature groups to drop. Overlapping groups are fine: each row drops exactly the listed columns.
GROUPS = {
    "CIP family": ["CIP_FAMILY"],
    # location
    "lat/long": ["INST_LATITUDE", "INST_LONGITUDE"],
    "state": ["INST_STABBR"],
    "all location": ["INST_LATITUDE", "INST_LONGITUDE", "INST_STABBR", "INST_REGION", "INST_LOCALE"],
    # selectivity
    "test-score detail (keep SAT_AVG)": ["INST_SATVR25", "INST_SATVR75", "INST_SATMT25", "INST_SATMT75",
                                         "INST_ACTCMMID"],
    "all selectivity": ["INST_SAT_AVG", "INST_SATVR25", "INST_SATVR75", "INST_SATMT25", "INST_SATMT75",
                        "INST_ACTCMMID", "INST_ADM_RATE", "INST_OPENADMP"],
    # cost and resources
    "cost detail (keep COSTT4_A)": ["INST_TUITIONFEE_IN", "INST_TUITIONFEE_OUT", "INST_NPT4", "INST_TUITFTE"],
    "all cost": ["INST_TUITIONFEE_IN", "INST_TUITIONFEE_OUT", "INST_COSTT4_A", "INST_NPT4", "INST_TUITFTE"],
    "resources": ["INST_AVGFACSAL", "INST_PFTFAC", "INST_INEXPFTE", "INST_STUFACR", "INST_ENDOWBEGIN"],
    # student body
    "race/gender mix": ["INST_UGDS_WOMEN", "INST_UGDS_WHITE", "INST_UGDS_BLACK", "INST_UGDS_HISP",
                        "INST_UGDS_ASIAN"],
    "socioeconomic": ["INST_PCTPELL", "INST_PCTFLOAN", "INST_MD_FAMINC", "INST_FIRST_GEN", "INST_UG25ABV",
                      "INST_AGE_ENTRY"],
    "size": ["INST_UGDS", "INST_PPTUG_EF", "INST_NUMBRANCH"],
    # classification / mission
    "Carnegie class": ["INST_CCBASIC", "INST_CCSIZSET", "INST_CCUGPROF"],
    "mission flags": ["INST_HBCU", "INST_MENONLY", "INST_WOMENONLY", "INST_RELAFFIL", "INST_DISTANCEONLY",
                      "INST_PREDDEG", "INST_HIGHDEG"],
    # program-level (from the Field-of-Study file)
    "program size/debt": ["IPEDSCOUNT1", "IPEDSCOUNT2", "DEBT_ALL_STGP_ANY_MDN"],
}


def without(columns):
    return ([c for c in BASE_CATEGORICAL if c not in columns], [c for c in BASE_NUMERIC if c not in columns])


def cross_validate(training_set, feature_set, folds, params=PARAMS):
    """Mean/std CV RMSE at the tree count with the lowest mean CV RMSE."""
    curves = []
    for fit_idx, val_idx in folds:
        fit_df, val_df = training_set.iloc[fit_idx], training_set.iloc[val_idx]
        (X_fit, y_fit), (X_val, y_val) = xg.prepare(feature_set, fit_df, val_df)
        # No early stopping: train the full MAX_TREES and record the validation curve
        model = xg.train_model(X_fit, y_fit, n_estimators=MAX_TREES, **params)
        curve = [rmse(y_val, model.predict(X_val, iteration_range=(0, t)))
                 for t in range(50, MAX_TREES + 1, 50)]
        curves.append(curve)
    curves = np.array(curves)                      # folds x checkpoints
    best = curves.mean(axis=0).argmin()
    return curves[:, best], (best + 1) * 50      # per-fold RMSE at the chosen tree count


def dev_score(training_set, tuning_set, feature_set, n_trees, params=PARAMS):
    (X_train, y_train), (X_dev, y_dev) = xg.prepare(feature_set, training_set, tuning_set)
    model = xg.train_model(X_train, y_train, n_estimators=n_trees, **params)
    return rmse(y_dev, model.predict(X_dev))


if __name__ == "__main__":
    training_set, tuning_set, _ = load_unified()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(training_set, groups=training_set["OPEID6"]))

    rows = []
    variants = {"(none: all features)": (BASE_CATEGORICAL, BASE_NUMERIC)}
    variants.update({name: without(cols) for name, cols in GROUPS.items()})
    for name, feature_set in variants.items():
        fold_rmse, n_trees = cross_validate(training_set, feature_set, folds)
        if not rows:
            base_folds = fold_rmse
        # Paired comparison: same folds as the all-features baseline, so fold difficulty cancels out
        diff = fold_rmse - base_folds
        dev = dev_score(training_set, tuning_set, feature_set, n_trees)
        n_features = len(feature_set[0]) + len(feature_set[1])
        rows.append({"dropped": name, "n_features": n_features, "n_trees": n_trees,
                     "cv_rmse": fold_rmse.mean(), "cv_std": fold_rmse.std(),
                     "cv_change": diff.mean(), "cv_change_se": diff.std(ddof=1) / np.sqrt(N_FOLDS) if rows else 0.0,
                     "folds_worse": int((diff > 0).sum()), "dev_rmse": dev})
        print(f"{name:35s} {n_features:3d} feats  CV {fold_rmse.mean():,.0f}  change {diff.mean():+,.0f}  "
              f"dev {dev:,.0f}", flush=True)

    results = pd.DataFrame(rows)
    base = results.iloc[0]
    results["dev_change"] = results["dev_rmse"] - base["dev_rmse"]
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "xgb_feature_groups.csv", index=False)

    print("\nChange vs. all features (positive = dropping the group hurts, i.e. the group is useful).")
    print("cv_change_se = standard error of the paired per-fold difference; folds_worse = of 5 folds.")
    fmt = {c: "{:,.0f}".format for c in ["cv_rmse", "cv_std", "dev_rmse", "cv_change_se"]}
    fmt.update({c: "{:+,.0f}".format for c in ["cv_change", "dev_change"]})
    print(results.sort_values("cv_change", ascending=False).to_string(index=False, formatters=fmt))
