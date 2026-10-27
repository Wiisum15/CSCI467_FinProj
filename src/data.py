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


