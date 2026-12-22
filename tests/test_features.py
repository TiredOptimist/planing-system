import numpy as np
import pandas as pd
import pytest

from forecast import config
from forecast.features import MIN_HISTORY_STEPS, build_features, build_targets


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    index = pd.date_range("2021-01-01", periods=400, freq="2h")
    return pd.DataFrame(
        {
            "P_in": 40 + rng.normal(size=400).cumsum() * 0.1,
            "P_out": 45 + rng.normal(size=400).cumsum() * 0.1,
            "GPAinwork": rng.integers(0, 3, size=400).astype(float),
            "Tnv": rng.normal(size=400),
        },
        index=index,
    )


def test_features_at_t_do_not_depend_on_values_after_t(frame):
    origin = 300
    changed = frame.copy()
    changed.iloc[origin + 1:, :] = 999.0

    before = build_features(frame).iloc[origin]
    after = build_features(changed).iloc[origin]

    pd.testing.assert_series_equal(before, after)


def test_features_are_level_free(frame):
    shifted = frame.copy()
    shifted[["P_in", "P_out"]] += 7.0

    original = build_features(frame).iloc[MIN_HISTORY_STEPS:]
    moved = build_features(shifted).iloc[MIN_HISTORY_STEPS:]

    pd.testing.assert_frame_equal(original.drop(columns="spread"), moved.drop(columns="spread"))


def test_first_rows_without_full_history_are_incomplete(frame):
    features = build_features(frame)

    assert features.iloc[:MIN_HISTORY_STEPS].isna().any(axis=1).all()
    assert not features.iloc[MIN_HISTORY_STEPS:].isna().any().any()


def test_targets_are_the_next_twelve_values(frame):
    targets = build_targets(frame, "P_in")

    assert targets.shape[1] == config.HORIZON_STEPS
    assert targets.iloc[10].tolist() == frame["P_in"].iloc[11:23].tolist()
