"""Two structural regularizers for XGBoost, scored with the same grouped 5-fold CV as
xgb_feature_groups.py (paired against the unconstrained baseline).

1. Monotone constraints: force predicted earnings to move in one direction with a feature
   (e.g. never decrease as SAT_AVG rises), all else equal. Stops trees from learning school-specific
   wiggles like "SAT 1310 earns more than SAT 1320". Only numeric features can be constrained.

2. Categorical split limits: for high-cardinality categoricals (CIPCODE 302 values, STABBR 50+,
   CCBASIC 29), XGBoost sorts categories by gradient and searches for the best partition.
   - max_cat_threshold (default 64): max categories that can go to one side of a split.
     Smaller = coarser groupings, less room to fit noise.
   - max_cat_to_onehot: categoricals with fewer categories than this use one-vs-rest splits
     (one category vs. all others) instead of partitions. Setting it above 302 makes every
     categorical one-vs-rest.

Run: python src/xgb_constraints.py
Output: results/xgb_constraints.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from data import load_unified
from xgb_feature_groups import N_FOLDS, PARAMS, cross_validate, dev_score


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FEATURE_SET = "inst"

# +1 = prediction may only rise with the feature, -1 = may only fall
SELECTIVITY = {"INST_SAT_AVG": 1, "INST_SATVR25": 1, "INST_SATVR75": 1, "INST_SATMT25": 1,
               "INST_SATMT75": 1, "INST_ACTCMMID": 1, "INST_ADM_RATE": -1}
WEALTH = {"INST_AVGFACSAL": 1, "INST_MD_FAMINC": 1}
EXTENDED = {"INST_PCTPELL": -1, "INST_INEXPFTE": 1, "INST_ENDOWBEGIN": 1}

VARIANTS = {
    "baseline (no constraints)": {},
    # monotone constraints
    "monotone: selectivity": {"monotone_constraints": SELECTIVITY},
    "monotone: + fac. salary, family income": {"monotone_constraints": {**SELECTIVITY, **WEALTH}},
    "monotone: + Pell, spending, endowment": {"monotone_constraints": {**SELECTIVITY, **WEALTH, **EXTENDED}},
    # categorical split limits
    "max_cat_threshold=4": {"max_cat_threshold": 4},
    "max_cat_threshold=8": {"max_cat_threshold": 8},
    "max_cat_threshold=16": {"max_cat_threshold": 16},
    "max_cat_threshold=32": {"max_cat_threshold": 32},
    "one-vs-rest for all categoricals": {"max_cat_to_onehot": 400},
}


if __name__ == "__main__":
    training_set, tuning_set, _ = load_unified()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(training_set, groups=training_set["OPEID6"]))

    rows = []
    for name, extra in VARIANTS.items():
        params = {**PARAMS, **extra}
        fold_rmse, n_trees = cross_validate(training_set, FEATURE_SET, folds, params)
        if not rows:
            base_folds = fold_rmse
        diff = fold_rmse - base_folds
        dev = dev_score(training_set, tuning_set, FEATURE_SET, n_trees, params)
        rows.append({"variant": name, "n_trees": n_trees, "cv_rmse": fold_rmse.mean(),
                     "cv_change": diff.mean(),
                     "cv_change_se": diff.std(ddof=1) / np.sqrt(N_FOLDS) if rows else 0.0,
                     "folds_better": int((diff < 0).sum()), "dev_rmse": dev})
        print(f"{name:40s} CV {fold_rmse.mean():,.0f}  change {diff.mean():+,.0f}  dev {dev:,.0f}", flush=True)

    results = pd.DataFrame(rows)
    results["dev_change"] = results["dev_rmse"] - results["dev_rmse"].iloc[0]
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "xgb_constraints.csv", index=False)

    print("\nChange vs. baseline (negative = the constraint helps). folds_better = of 5 folds.")
    fmt = {c: "{:,.0f}".format for c in ["cv_rmse", "cv_change_se", "dev_rmse"]}
    fmt.update({c: "{:+,.0f}".format for c in ["cv_change", "dev_change"]})
    print(results.to_string(index=False, formatters=fmt))
