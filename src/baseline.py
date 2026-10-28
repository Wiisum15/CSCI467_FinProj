import numpy as np


from data import load_data
from evaluate import rmse


def fit_mean(df):
    return df["EARN_MDN_4YR"].mean()


def predict_maj(df, raw_mean):
    return np.full(len(df), raw_mean)


def fit_mean_major(df):
    return df.groupby("CIPCODE")["EARN_MDN_4YR"].mean()


def predict_mean_major(df, major_mean, raw_mean):
    # Majors absent from the training set fall back to the overall training mean
    return df["CIPCODE"].map(major_mean).fillna(raw_mean).to_numpy()


if __name__ == "__main__":
    training_set, tuning_set, testing_set = load_data()

    raw_mean = fit_mean(training_set)
    major_mean = fit_mean_major(training_set)

    for name, df in [("train", training_set), ("dev", tuning_set)]:
        y = df["EARN_MDN_4YR"]
        print(f"Overall mean  {name} RMSE: {rmse(y, predict_maj(df, raw_mean)):,.0f}")
        print(f"Major mean    {name} RMSE: {rmse(y, predict_mean_major(df, major_mean, raw_mean)):,.0f}")
