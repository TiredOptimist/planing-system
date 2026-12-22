import numpy as np


def mape(y_true, y_pred, exclude=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0)
    if exclude is not None:
        valid &= ~np.asarray(exclude, dtype=bool)
    if not valid.any():
        return float("nan")
    return float(np.mean(np.abs(y_true[valid] - y_pred[valid]) / y_true[valid]) * 100)
