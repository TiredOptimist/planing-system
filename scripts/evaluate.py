import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

from forecast import baseline, config, data, train
from forecast.evaluate import evaluation_origins, horizon_matrix, horizon_offsets, score
from forecast.split import chronological_split

MAPE_LIMIT = 25.0
EXAMPLES_DIR = config.REPORTS_DIR / "forecast_examples"


def fit_linear(frame, target, bounds):
    dataset = train.drop_incomplete(train.make_dataset(frame, target, train.training_origins(bounds, bounds.test_start)))
    return LinearRegression().fit(dataset.features, train.encode_targets(dataset))


def evaluate_pair(frame, station, target, bounds):
    payload = train.load_model(station, target)
    origins = evaluation_origins(bounds)
    test = train.make_dataset(frame, target, origins)
    values = frame[target].to_numpy()

    predictions = {
        "rf": train.predict(payload["model"], test.features, test.base),
        "linear": train.predict(fit_linear(frame, target, bounds), test.features, test.base),
        "daily_naive": baseline.seasonal_naive(values, test.origins),
        "last_value": baseline.persistence(values, test.origins),
    }
    scores = {name: score(frame, target, matrix, test.origins) for name, matrix in predictions.items()}

    running = frame["GPAinwork"].ffill().fillna(0).to_numpy()[test.origins] > 0
    by_regime = {
        label: score(frame, target, predictions["rf"][mask], test.origins[mask])["mape"]
        for label, mask in (("ГПА стоят", ~running), ("ГПА работают", running))
    }
    return predictions, scores, by_regime, test


def plot_examples(station, frame, results):
    fig, axes = plt.subplots(len(config.TARGETS), 3, figsize=(15, 6), sharex="col")
    for row, target in enumerate(config.TARGETS):
        predictions, _, _, test = results[target]
        picks = np.quantile(np.arange(len(test.origins)), [0.2, 0.5, 0.8]).astype(int)
        for column, pick in enumerate(picks):
            origin = test.origins[pick]
            axis = axes[row, column]
            history = slice(origin - 12, origin + 1)
            future = np.arange(origin + 1, origin + 13)
            axis.plot(frame.index[history], frame[target].iloc[history], color="gray", label="история")
            axis.plot(frame.index[future], frame[target].to_numpy()[future], "k-", label="факт")
            axis.plot(frame.index[future], predictions["rf"][pick], "r--", label="RF")
            axis.plot(frame.index[future], predictions["daily_naive"][pick], "b:", label="как вчера")
            axis.set_title(f"{target}, старт {frame.index[origin]:%Y-%m-%d %H:%M}", fontsize=9)
            axis.tick_params(axis="x", labelrotation=30, labelsize=7)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(station)
    fig.savefig(EXAMPLES_DIR / f"{station}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def format_report(table, horizons, regimes):
    names = {"rf": "RF", "linear": "LinearRegression", "daily_naive": "как вчера", "last_value": "последнее значение"}
    lines = [
        "# Метрики на test",
        "",
        "Test: 2023-05-27 – 2023-12-31. Rolling-origin: каждая отметка test — старт прогноза на 24 ч (12 точек "
        "на 2-ч сетке), оценка только на фактических отметках. MAPE, %.",
        "",
        "Модели обучены на train + validation. Параметры RF подобраны на validation (см. [tuning.md](tuning.md)).",
        "",
        f"## Главная таблица (порог ТЗ ≤ {MAPE_LIMIT:.0f}%)",
        "",
        "| Станция | Показатель | RF | ≤ 25% | LinearRegression | как вчера | последнее значение | RF лучше «как вчера» |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for (station, target), scores in table.items():
        rf = scores["rf"]["mape"]
        lines.append(
            f"| {station} | {target} | {rf:.2f} | {'да' if rf <= MAPE_LIMIT else 'нет'} "
            f"| {scores['linear']['mape']:.2f} | {scores['daily_naive']['mape']:.2f} "
            f"| {scores['last_value']['mape']:.2f} | {'да' if rf < scores['daily_naive']['mape'] else 'нет'} |"
        )
    steps = [f"{(k + 1) * config.STEP_HOURS} ч" for k in range(config.HORIZON_STEPS)]
    lines += ["", "## MAPE RF по горизонтам, %", "", "| Станция | Показатель | " + " | ".join(steps) + " |",
              "|---|---|" + "---|" * len(steps)]
    for (station, target), scores in table.items():
        lines.append(f"| {station} | {target} | " + " | ".join(f"{v:.2f}" for v in scores["rf"]["per_horizon"]) + " |")
    lines += ["", "## MAPE «последнее значение» по горизонтам, %", "", "| Станция | Показатель | " + " | ".join(steps) + " |",
              "|---|---|" + "---|" * len(steps)]
    for (station, target), scores in table.items():
        lines.append(f"| {station} | {target} | " + " | ".join(f"{v:.2f}" for v in scores["last_value"]["per_horizon"]) + " |")
    lines += ["", "## MAPE RF по режиму ГПА в момент старта, %", "", "| Станция | Показатель | ГПА стоят | ГПА работают |", "|---|---|---|---|"]
    for (station, target), by_regime in regimes.items():
        lines.append(f"| {station} | {target} | {by_regime['ГПА стоят']:.2f} | {by_regime['ГПА работают']:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    table, regimes = {}, {}
    for station in config.STATIONS:
        frame = data.load_processed(station)
        bounds = chronological_split(len(frame))
        results = {}
        for target in config.TARGETS:
            results[target] = evaluate_pair(frame, station, target, bounds)
            table[(station, target)] = results[target][1]
            regimes[(station, target)] = results[target][2]
        plot_examples(station, frame, results)
    report = format_report(table, None, regimes)
    (config.REPORTS_DIR / "metrics.md").write_text(report, encoding="utf-8")
    payload = {f"{s}/{t}": {name: v["mape"] for name, v in scores.items()} for (s, t), scores in table.items()}
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
