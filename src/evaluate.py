import numpy as np


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def mae(y_true, y_pred):
    return np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)))


def r2(y_true, y_pred):
    y_true = np.asarray(y_true)
    return 1 - np.sum((y_true - np.asarray(y_pred)) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
