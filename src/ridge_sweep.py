import numpy as np
import pandas as pd
from pathlib import Path

from data import load_data
from evaluate import mae, rmse
from linear_regression import gradient_descent, predict, prepare_features


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
LEARNING_RATE = 0.2
EPOCHS = 20000
L2_VALUES = [0.0, 0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.01, 0.1]


def closed_form_ridge(X, y, l2):
    # Minimizes mean((Xw + b - y)^2) + l2 * ||w||^2 with an unpenalized bias
    n, d = X.shape
    A = np.c_[X, np.ones(n)]
    penalty = np.eye(d + 1) * l2 * n
    penalty[-1, -1] = 0
    if l2 == 0:
        # One-hot groups are collinear with the bias, so plain least squares needs lstsq
        w = np.linalg.lstsq(A, y, rcond=None)[0]
    else:
        w = np.linalg.solve(A.T @ A + penalty, A.T @ y)
    return w[:-1], w[-1]


if __name__ == "__main__":
    training_set, tuning_set, testing_set = load_data()
    X_train, X_dev = prepare_features(training_set, tuning_set)
    y_train = training_set["EARN_MDN_4YR"].to_numpy(dtype=float)
    y_dev = tuning_set["EARN_MDN_4YR"].to_numpy(dtype=float)

    rows = []
    for l2 in L2_VALUES:
        with np.errstate(all="ignore"):
            weights, bias = gradient_descent(X_train, y_train, LEARNING_RATE, EPOCHS, l2=l2)
            dev_pred = predict(X_dev, weights, bias)
            cf_weights, cf_bias = closed_form_ridge(X_train, y_train, l2)
        diverged = not np.all(np.isfinite(dev_pred))
        rows.append({
            "l2": l2,
            "train_rmse": np.nan if diverged else rmse(y_train, predict(X_train, weights, bias)),
            "dev_rmse": np.nan if diverged else rmse(y_dev, dev_pred),
            "dev_mae": np.nan if diverged else mae(y_dev, dev_pred),
            "closed_form_dev_rmse": rmse(y_dev, predict(X_dev, cf_weights, cf_bias)),
            "weight_norm": np.nan if diverged else np.linalg.norm(weights),
            "diverged": diverged,
        })

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "ridge_sweep.csv", index=False)
    print(f"Ridge sweep (lr={LEARNING_RATE}, epochs={EPOCHS})")
    print(results.to_string(index=False))
