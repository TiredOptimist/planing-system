import numpy as np
import pytest

from forecast import config, data, train
from forecast.features import MIN_HISTORY_STEPS, build_features
from forecast.split import chronological_split

SMALL_PARAMS = {"n_estimators": 5, "max_depth": 5, "min_samples_leaf": 10}


@pytest.fixture(scope="module")
def frame():
    return data.load_processed(config.STATIONS[0])


def test_encode_decode_roundtrip():
    dataset = train.Dataset(
        features=np.zeros((2, 1)),
        targets=np.array([[41.0, 42.0], [50.0, 49.0]]),
        base=np.array([40.0, 51.0]),
        origins=np.array([0, 1]),
        columns=("x",),
    )

    restored = train.decode_predictions(train.encode_targets(dataset), dataset.base)

    assert np.allclose(restored, dataset.targets)


def test_dataset_skips_origins_without_history(frame):
    dataset = train.make_dataset(frame, "P_in", np.arange(0, 200))

    assert dataset.origins.min() == MIN_HISTORY_STEPS


def test_drop_incomplete_removes_nan_rows(frame):
    dataset = train.make_dataset(frame, "P_in", np.arange(0, len(frame)))

    complete = train.drop_incomplete(dataset)

    assert np.isfinite(complete.features).all()
    assert np.isfinite(complete.targets).all()


def test_training_targets_never_reach_validation_period(frame):
    bounds = chronological_split(len(frame))

    origins = train.training_origins(bounds, bounds.validation_start)

    assert origins.max() + config.HORIZON_STEPS < bounds.validation_start


def test_forest_predicts_twelve_steps(frame):
    bounds = chronological_split(len(frame))
    dataset = train.drop_incomplete(train.make_dataset(frame, "P_in", train.training_origins(bounds, bounds.validation_start)))

    model = train.fit_forest(dataset, SMALL_PARAMS)

    assert train.predict(model, dataset.features[:3], dataset.base[:3]).shape == (3, config.HORIZON_STEPS)


@pytest.mark.parametrize("station", config.STATIONS)
@pytest.mark.parametrize("target", config.TARGETS)
def test_saved_model_matches_current_features(frame, station, target):
    payload = train.load_model(station, target)

    assert payload["columns"] == tuple(build_features(frame).columns)
    assert payload["station"] == station
    assert payload["target"] == target
