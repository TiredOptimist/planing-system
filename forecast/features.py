import pandas as pd

from forecast import config

RECENT_LAG_STEPS = tuple(range(config.HORIZON_STEPS))
LONG_LAG_STEPS = (12, 24, 84)
LAG_STEPS = RECENT_LAG_STEPS + LONG_LAG_STEPS
ROLLING_STEPS = 12
MIN_HISTORY_STEPS = max(LAG_STEPS)


def build_features(frame):
    """Level-free features: lags are differences to the current value, so a shifted
    pressure level (as in the test period) does not push trees outside what they saw."""
    features = {}
    for target in config.TARGETS:
        series = frame[target]
        for lag in LAG_STEPS[1:]:
            features[f"{target}_d{lag}"] = series.shift(lag) - series
        rolling = series.rolling(ROLLING_STEPS)
        features[f"{target}_dmean{ROLLING_STEPS}"] = rolling.mean() - series
        features[f"{target}_std{ROLLING_STEPS}"] = rolling.std()
    features["spread"] = frame["P_out"] - frame["P_in"]
    features["GPAinwork"] = frame["GPAinwork"].ffill().fillna(0)
    features["Tnv"] = frame["Tnv"]
    features["hour"] = frame.index.hour
    features["day_of_week"] = frame.index.day_of_week
    features["month"] = frame.index.month
    return pd.DataFrame(features, index=frame.index)


def build_targets(frame, target):
    return pd.DataFrame(
        {step: frame[target].shift(-step) for step in range(1, config.HORIZON_STEPS + 1)},
        index=frame.index,
    )
