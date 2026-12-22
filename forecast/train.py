import itertools
import time
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from forecast import config
from forecast.evaluate import horizon_matrix, horizon_offsets, score
from forecast.features import MIN_HISTORY_STEPS, build_features, build_targets

PARAM_GRID = {
    "n_estimators": (50, 100),
    "max_depth": (10, None),
    "min_samples_leaf": (10, 30),
}


@dataclass(frozen=True)
class Dataset:
    features: np.ndarray
    targets: np.ndarray
    base: np.ndarray
    origins: np.ndarray
    columns: tuple


def model_path(station, target):
    return config.MODELS_DIR / f"{station}_{target}.joblib"


def make_dataset(frame, target, origins):
    features = build_features(frame)
    targets = build_targets(frame, target)
    origins = origins[origins >= MIN_HISTORY_STEPS]
    return Dataset(
        features=features.to_numpy()[origins],
        targets=targets.to_numpy()[origins],
        base=frame[target].to_numpy()[origins],
        origins=origins,
        columns=tuple(features.columns),
    )


def drop_incomplete(dataset):
    complete = np.isfinite(dataset.features).all(axis=1) & np.isfinite(dataset.targets).all(axis=1)
    complete &= np.isfinite(dataset.base)
    return Dataset(
        features=dataset.features[complete],
        targets=dataset.targets[complete],
        base=dataset.base[complete],
        origins=dataset.origins[complete],
        columns=dataset.columns,
    )


def encode_targets(dataset):
    return dataset.targets - dataset.base[:, None]


def decode_predictions(raw, base):
    return raw + base[:, None]


def fit_forest(dataset, params):
    model = RandomForestRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=0.5,
        n_jobs=-1,
        random_state=config.RANDOM_STATE,
    )
    return model.fit(dataset.features, encode_targets(dataset))


def predict(model, features, base):
    return decode_predictions(model.predict(features), base)


def training_origins(bounds, upto):
    return np.arange(0, upto - config.HORIZON_STEPS)


def validation_origins(bounds):
    return np.arange(bounds.validation_start - 1, bounds.test_start - 1 - config.HORIZON_STEPS)


def parameter_combinations():
    keys = list(PARAM_GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*PARAM_GRID.values())]


def tune(frame, target, bounds):
    train = drop_incomplete(make_dataset(frame, target, training_origins(bounds, bounds.validation_start)))
    origins = validation_origins(bounds)
    validation = make_dataset(frame, target, origins)
    results = []
    for params in parameter_combinations():
        started = time.perf_counter()
        model = fit_forest(train, params)
        predictions = predict(model, validation.features, validation.base)
        error = score(frame, target, predictions, validation.origins)["mape"]
        results.append({**params, "validation_mape": error, "seconds": time.perf_counter() - started})
    return sorted(results, key=lambda row: row["validation_mape"])


def fit_final(frame, target, bounds, params):
    dataset = drop_incomplete(make_dataset(frame, target, training_origins(bounds, bounds.test_start)))
    return fit_forest(dataset, params), dataset.columns


def save_model(station, target, model, params, columns):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"model": model, "params": params, "columns": columns, "station": station, "target": target}
    joblib.dump(payload, model_path(station, target), compress=3)


def load_model(station, target):
    return joblib.load(model_path(station, target))
