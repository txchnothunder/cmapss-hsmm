import numpy as np


def rmse(pred, true):
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def phm_score(pred, true):
    d = np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def interval_coverage(lower, upper, true):
    true = np.asarray(true, dtype=float)
    inside = (true >= np.asarray(lower)) & (true <= np.asarray(upper))
    return float(np.mean(inside))
