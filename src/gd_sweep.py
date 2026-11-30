import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from data import load_data
from evaluate import mae, rmse
from linear_regression import gradient_descent, predict, prepare_features


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
LEARNING_RATES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
EPOCHS = [5000, 20000]


if __name__ == "__main__":
    training_set, tuning_set, testing_set = load_data()
    X_train, X_dev = prepare_features(training_set, tuning_set)
    y_train = training_set["EARN_MDN_4YR"].to_numpy(dtype=float)
    y_dev = tuning_set["EARN_MDN_4YR"].to_numpy(dtype=float)

    # Closed-form least squares on the same features: the optimum GD should converge to
    A_train = np.c_[X_train, np.ones(len(X_train))]
    A_dev = np.c_[X_dev, np.ones(len(X_dev))]
    w_exact = np.linalg.lstsq(A_train, y_train, rcond=None)[0]
    exact_train_rmse = rmse(y_train, A_train @ w_exact)
    exact_dev_rmse = rmse(y_dev, A_dev @ w_exact)

    rows = []
    curves = {}
    for epochs in EPOCHS:
        for lr in LEARNING_RATES:
            history = []
            with np.errstate(all="ignore"):
                weights, bias = gradient_descent(X_train, y_train, lr, epochs, loss_history=history)
                train_pred = predict(X_train, weights, bias)
                dev_pred = predict(X_dev, weights, bias)
            diverged = not np.all(np.isfinite(dev_pred))
            rows.append({
                "learning_rate": lr,
                "epochs": epochs,
                "train_rmse": np.nan if diverged else rmse(y_train, train_pred),
                "dev_rmse": np.nan if diverged else rmse(y_dev, dev_pred),
                "dev_mae": np.nan if diverged else mae(y_dev, dev_pred),
                "diverged": diverged,
            })
            if epochs == max(EPOCHS) and not diverged:
                curves[lr] = np.sqrt(history)

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "gd_sweep.csv", index=False)
    print(results.to_string(index=False))
    print(f"\nClosed-form least squares: train RMSE {exact_train_rmse:,.0f}, dev RMSE {exact_dev_rmse:,.0f}")

    fig, ax = plt.subplots(figsize=(6, 4))
    for lr, curve in curves.items():
        ax.plot(np.arange(1, len(curve) + 1), curve, label=f"lr = {lr}")
    ax.axhline(exact_train_rmse, color="black", linestyle="--", linewidth=1, label="closed-form optimum")
    ax.set_xscale("log")
    ax.set_ylim(exact_train_rmse * 0.95, 21000)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training RMSE ($)")
    ax.set_title("Gradient descent convergence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "gd_loss_curve.png", dpi=200)
    print(f"Saved {RESULTS_DIR / 'gd_sweep.csv'} and {RESULTS_DIR / 'gd_loss_curve.png'}")
