from forecast import config
from forecast.evaluate import horizon_matrix, horizon_offsets

STEPS_PER_DAY = 24 // config.STEP_HOURS


def seasonal_naive(values, origins):
    return horizon_matrix(values, origins, horizon_offsets() - STEPS_PER_DAY)


def persistence(values, origins):
    return horizon_matrix(values, origins, horizon_offsets() * 0)
