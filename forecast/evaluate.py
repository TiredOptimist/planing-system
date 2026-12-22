import numpy as np

from forecast import config
from forecast.metrics import mape


def horizon_matrix(values, origins, offsets):
    return values[origins[:, None] + offsets[None, :]]


def evaluation_origins(bounds):
    first = bounds.test_start - 1
    last = bounds.size - 1 - config.HORIZON_STEPS
    return np.arange(first, last + 1)


def horizon_offsets():
    return np.arange(1, config.HORIZON_STEPS + 1)


def score(frame, target, predictions, origins):
    offsets = horizon_offsets()
    actual = horizon_matrix(frame[target].to_numpy(), origins, offsets)
    filled = horizon_matrix(frame["is_filled"].to_numpy(), origins, offsets)
    per_horizon = [
        mape(actual[:, k], predictions[:, k], exclude=filled[:, k])
        for k in range(len(offsets))
    ]
    overall = mape(actual, predictions, exclude=filled)
    return {"mape": overall, "per_horizon": per_horizon}
