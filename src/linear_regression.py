import numpy as np
import pandas as pd

from data import load_data
from evaluate import rmse


# Features used to predict earnings
NUMERIC_FEATURES = [
    "IPEDSCOUNT1",
    "IPEDSCOUNT2",
    "DEBT_ALL_STGP_ANY_MDN",
]

CATEGORICAL_FEATURES = [
    "CONTROL",
    "DISTANCE",
    "MAIN",
    "CIPCODE",
]


def prepare_features(train_df, dev_df):
    # Select the features from both datasets
    train_X = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    dev_X = dev_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()

    # Standardize numerical features using training statistics
    for col in NUMERIC_FEATURES:
        mean = train_X[col].mean()
        std = train_X[col].std()

        if std == 0:
            std = 1

        train_X[col] = (train_X[col] - mean) / std
        dev_X[col] = (dev_X[col] - mean) / std

    # Convert categorical features to strings
    for col in CATEGORICAL_FEATURES:
        train_X[col] = train_X[col].astype(str)
        dev_X[col] = dev_X[col].astype(str)

    # One-hot encode categorical features
    train_X = pd.get_dummies(
        train_X,
        columns=CATEGORICAL_FEATURES,
        dtype=float
    )

    dev_X = pd.get_dummies(
        dev_X,
        columns=CATEGORICAL_FEATURES,
        dtype=float
    )

    # Ensure both datasets have the same columns
    dev_X = dev_X.reindex(columns=train_X.columns, fill_value=0)

    X_train = train_X.to_numpy(dtype=float)
    X_dev = dev_X.to_numpy(dtype=float)

    return X_train, X_dev


def gradient_descent(X, y, learning_rate=0.01, epochs=5000, l2=0.0, loss_history=None):
    # Initialize weights and bias
    n, d = X.shape

    weights = np.zeros(d)
    bias = y.mean()

    # Update weights using gradient descent
    for epoch in range(epochs):
        predictions = X @ weights + bias
        errors = predictions - y

        # Record training MSE if a list was passed in (used for loss curves)
        if loss_history is not None:
            loss_history.append(np.mean(errors ** 2))

        # Calculate gradients of mean squared error, plus the ridge penalty l2 * ||w||^2
        # (the bias is not regularized)
        dw = (2 / n) * (X.T @ errors) + 2 * l2 * weights
        db = 2 * np.mean(errors)

        # Update parameters
        weights -= learning_rate * dw
        bias -= learning_rate * db

    return weights, bias


def predict(X, weights, bias):
    # Predict earnings using learned parameters
    return X @ weights + bias


if __name__ == "__main__":
    # Load training, development, and testing datasets
    training_set, tuning_set, testing_set = load_data()

    # Prepare features
    X_train, X_dev = prepare_features(
        training_set,
        tuning_set
    )

    # Extract actual earnings
    y_train = training_set["EARN_MDN_4YR"].to_numpy(dtype=float)
    y_dev = tuning_set["EARN_MDN_4YR"].to_numpy(dtype=float)

    # Train linear regression using gradient descent
    weights, bias = gradient_descent(
        X_train,
        y_train,
        learning_rate=0.01,
        epochs=5000
    )

    # Generate predictions
    train_predictions = predict(X_train, weights, bias)
    dev_predictions = predict(X_dev, weights, bias)

    # Evaluate model performance
    print("Linear Regression (Gradient Descent)")
    print("------------------------------------")
    print(f"Training RMSE: ${rmse(y_train, train_predictions):,.2f}")
    print(f"Development RMSE: ${rmse(y_dev, dev_predictions):,.2f}")