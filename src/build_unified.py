"""Build the unified program x institution dataset for the final-report models.

Output: academic_data/unified_bachelors.csv (one row per bachelor's program with 4-yr earnings).

- Rows: Field-of-Study file, CREDLEV == 3, EARN_MDN_4YR present. No other rows are dropped;
  missing features stay NaN so each model can decide how to handle them.
- Institution features are left-joined on UNITID and prefixed with INST_. Rows whose institution
  is absent from the Institution file (mostly closed schools) get INST_MATCHED = 0.
- SPLIT is assigned per OPEID6 (the institution's federal aid ID, shared by branch campuses), so
  every program from the same university/system lands in one split. Groups are shuffled with a
  fixed seed and filled to ~70/15/15 of rows.

Leakage: no EARN_*, *_NAT, BBRR*, repayment (RPY_*), default (CDR*), or institution-level
earnings columns are included as features. EARN_MDN_4YR / LOG_EARN_MDN_4YR are the targets.

Run: python src/build_unified.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FOS_PATH = ROOT / "academic_data/Most-Recent-Cohorts-Field-of-Study.csv"
INST_PATH = ROOT / "academic_data/Most-Recent-Cohorts-Institution.csv"
OUT_PATH = ROOT / "academic_data/unified_bachelors.csv"

SEED = 42
SPLIT_FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}

ID_COLS = ["UNITID", "OPEID6", "INSTNM", "CIPCODE", "CIPDESC"]
PROGRAM_FEATURES = ["CONTROL", "DISTANCE", "MAIN", "IPEDSCOUNT1", "IPEDSCOUNT2", "DEBT_ALL_STGP_ANY_MDN"]
TARGET = "EARN_MDN_4YR"

# Institution columns, grouped by theme. Categorical codes are kept as their raw codes.
INST_CATEGORICAL = [
    "STABBR", "REGION", "LOCALE",                    # location
    "CCBASIC", "CCSIZSET", "CCUGPROF",               # Carnegie classifications
    "HBCU", "WOMENONLY", "MENONLY", "RELAFFIL",      # mission / affiliation (RELAFFIL NaN = none)
    "PREDDEG", "HIGHDEG", "DISTANCEONLY", "OPENADMP",
]
INST_NUMERIC = [
    "LATITUDE", "LONGITUDE", "NUMBRANCH",
    # selectivity
    "ADM_RATE", "SAT_AVG", "SATVR25", "SATVR75", "SATMT25", "SATMT75", "ACTCMMID",
    # size and student body
    "UGDS", "PPTUG_EF", "UGDS_WOMEN", "UGDS_WHITE", "UGDS_BLACK", "UGDS_HISP", "UGDS_ASIAN",
    "UG25ABV", "AGE_ENTRY", "FIRST_GEN", "PCTPELL", "PCTFLOAN", "MD_FAMINC",
    # cost and resources
    "TUITIONFEE_IN", "TUITIONFEE_OUT", "COSTT4_A", "NPT4_PUB", "NPT4_PRIV",
    "AVGFACSAL", "PFTFAC", "INEXPFTE", "TUITFTE", "STUFACR", "ENDOWBEGIN",
    # institution-wide retention/completion: published before enrollment, but outcome-like
    "RET_FT4", "C150_4",
]


def load_programs():
    fos = pd.read_csv(FOS_PATH, usecols=ID_COLS + ["CREDLEV"] + PROGRAM_FEATURES + [TARGET],
                      dtype={"UNITID": str, "OPEID6": str, "CIPCODE": str}, low_memory=False)
    for col in ["IPEDSCOUNT1", "IPEDSCOUNT2", "DEBT_ALL_STGP_ANY_MDN", TARGET]:
        fos[col] = pd.to_numeric(fos[col], errors="coerce")  # "PS" -> NaN
    fos = fos[(fos["CREDLEV"] == 3) & fos[TARGET].notna()].drop(columns="CREDLEV")
    return fos.reset_index(drop=True)


def load_institutions():
    inst = pd.read_csv(INST_PATH, usecols=["UNITID"] + INST_CATEGORICAL + INST_NUMERIC,
                       dtype={"UNITID": str, "STABBR": str}, low_memory=False)
    for col in INST_NUMERIC + [c for c in INST_CATEGORICAL if c != "STABBR"]:
        inst[col] = pd.to_numeric(inst[col], errors="coerce")  # "PS" -> NaN
    # Public and private net price are mutually exclusive columns; merge into one.
    inst["NPT4"] = inst["NPT4_PUB"].fillna(inst["NPT4_PRIV"])
    inst = inst.drop(columns=["NPT4_PUB", "NPT4_PRIV"])
    inst["MATCHED"] = 1
    return inst.rename(columns={c: f"INST_{c}" for c in inst.columns if c != "UNITID"})


def assign_group_split(groups, seed=SEED):
    """Map each row to train/dev/test so that all rows sharing a group key share a split."""
    sizes = groups.value_counts()
    order = np.random.default_rng(seed).permutation(sizes.index.to_numpy())
    cumulative = sizes.loc[order].cumsum() / sizes.sum()
    train_cut = SPLIT_FRACTIONS["train"]
    dev_cut = train_cut + SPLIT_FRACTIONS["dev"]
    labels = np.where(cumulative <= train_cut, "train", np.where(cumulative <= dev_cut, "dev", "test"))
    return groups.map(dict(zip(order, labels)))


def build():
    programs = load_programs()
    data = programs.merge(load_institutions(), on="UNITID", how="left", validate="many_to_one")
    data["INST_MATCHED"] = data["INST_MATCHED"].fillna(0).astype(int)
    data["LOG_EARN_MDN_4YR"] = np.log(data[TARGET])
    data["SPLIT"] = assign_group_split(data["OPEID6"])

    # Sanity checks: no institution spans splits, row count unchanged by the join.
    assert len(data) == len(programs)
    assert (data.groupby("OPEID6")["SPLIT"].nunique() == 1).all()

    data.to_csv(OUT_PATH, index=False)
    return data


if __name__ == "__main__":
    df = build()
    print(f"Wrote {len(df):,} rows x {df.shape[1]} cols to {OUT_PATH.relative_to(ROOT)}")
    print(f"Institution match rate: {df['INST_MATCHED'].mean():.1%}")
    summary = df.groupby("SPLIT").agg(rows=("SPLIT", "size"), institutions=("OPEID6", "nunique"),
                                      mean_earn=(TARGET, "mean"))
    summary["row_frac"] = summary["rows"] / len(df)
    print(summary.loc[["train", "dev", "test"]].round(3).to_string())
