import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from forecast.hourly import TRAIN_END, inputs, matrix


def reservoir(sequence):
    """Рекуррентная сеть Echo State с обучаемым линейным выходом."""
    rng = np.random.default_rng(42)
    recurrent = rng.normal(size=(32, 32))
    recurrent *= 0.85 / max(abs(np.linalg.eigvals(recurrent)))
    weights = rng.normal(size=32)
    state = np.zeros((len(sequence), 32))
    for value in np.nan_to_num(sequence.T):
        state = np.tanh(state @ recurrent + value[:, None] * weights)
    return state


def expand(x):
    return np.column_stack((x.repeat(24, axis=0), np.tile(np.arange(24), len(x))))


def estimates(model, features, seq, base):
    x = model["scale"].transform(features[model["columns"]].fillna(model["median"]))
    boost = model["boost"].predict(expand(x)).reshape(-1, 24)
    echo = model["echo"].predict(np.column_stack((x, reservoir(seq))))
    return {"boost": base[:, None] + boost, "echo": base[:, None] + echo,
            "last": np.repeat(base[:, None], 24, axis=1)}


def fit(frame, target):
    days = pd.date_range("2021-01-09", "2023-10-24")
    features, seq, base = inputs(frame, target, days)
    truth = matrix(frame[target], days)
    train = (days < TRAIN_END) & np.isfinite(truth).all(axis=1) & np.isfinite(base)
    columns = features.columns[features[train].isna().mean() <= 0.5]
    median = features.loc[train, columns].median()
    scale = StandardScaler()
    x = scale.fit_transform(features.loc[train, columns].fillna(median))
    residual = truth[train] - base[train, None]
    boost = HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=9, learning_rate=.055,
                                         early_stopping=False, random_state=42, loss="absolute_error")
    boost.fit(expand(x), residual.ravel())
    echo = Ridge(alpha=750).fit(np.column_stack((x, reservoir(seq[train]))), residual)
    model = dict(scale=scale, median=median, columns=columns, boost=boost, echo=echo,
                 pressure_cutoff=22)
    candidates = estimates(model, features, seq, base)
    select = (days >= "2023-07-01") & (days < "2023-08-25")
    errors = {name: np.nanmean(abs(pred[select] / truth[select] - 1))
              for name, pred in candidates.items() if name != "last"}
    model["winner"] = min(errors, key=errors.get)
    calibration = days >= "2023-09-01"
    diff = abs(truth[calibration] - candidates[model["winner"]][calibration])
    model["width"] = np.nanquantile(diff, .90, axis=0, method="higher")
    return model


def predict(model, frame, target, days):
    if model.get("pressure_cutoff") != 22:
        raise ValueError("Обновите модель для границы P_Fact 22:00")
    features, seq, base = inputs(frame, target, days)
    if not np.isfinite(base).all() or features[["P_in", "P_out"]].isna().any().any():
        raise ValueError("Недостаточно свежих измерений давления КС")
    result = estimates(model, features, seq, base)
    result["selected"] = result[model["winner"]]
    result["low"] = result["selected"] - model["width"]
    result["high"] = result["selected"] + model["width"]
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Невозможно рассчитать прогноз")
    return result


