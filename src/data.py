import pandas as pd
import numpy as np

from pathlib import Path



def load_data(file_path = Path(__file__).resolve().parents[1] / Path("academic_data/Most-Recent-Cohorts-Field-of-Study.csv"), seed=42):

    keep_fields = ["UNITID", "OPEID6", "INSTNM", "CIPDESC", "CREDLEV", "CIPCODE", "CONTROL", "DISTANCE",
                   "MAIN", "IPEDSCOUNT1", "IPEDSCOUNT2", "DEBT_ALL_STGP_ANY_MDN", "EARN_MDN_4YR"]
    data = pd.read_csv(file_path, usecols=keep_fields, dtype={"CIPCODE": str, "OPEID6": str, "UNITID": str})

    for column in ["IPEDSCOUNT1", "IPEDSCOUNT2", "DEBT_ALL_STGP_ANY_MDN", "EARN_MDN_4YR"]:
        data[column] = pd.to_numeric(data[column], errors='coerce')

    data = data[data["CREDLEV"] == 3]

    data = data.dropna(subset=["EARN_MDN_4YR", "DEBT_ALL_STGP_ANY_MDN", "IPEDSCOUNT2", "IPEDSCOUNT1"])

    data = data.sample(frac=1, ignore_index=True, random_state=seed)

    full_length = len(data)

    training_size = int(full_length * 0.70)
    tuning_size = int(full_length * 0.15)

    training_set = data.iloc[:training_size]
    tuning_set = data.iloc[training_size: training_size + tuning_size]
    testing_set = data.iloc[training_size + tuning_size:]

    return training_set, tuning_set, testing_set


def load_unified(file_path = Path(__file__).resolve().parents[1] / Path("academic_data/unified_bachelors.csv")):
    """Final-report data: programs joined with institution features (built by src/build_unified.py).

    Uses the SPLIT column written by build_unified.py, which keeps every program from the same
    institution (OPEID6) in one split. Every final-report model should load data through here so
    all models are compared on identical rows.
    """
    data = pd.read_csv(file_path, dtype={"UNITID": str, "OPEID6": str, "CIPCODE": str, "INST_STABBR": str},
                       low_memory=False)
    training_set = data[data["SPLIT"] == "train"].reset_index(drop=True)
    tuning_set = data[data["SPLIT"] == "dev"].reset_index(drop=True)
    testing_set = data[data["SPLIT"] == "test"].reset_index(drop=True)
    return training_set, tuning_set, testing_set

