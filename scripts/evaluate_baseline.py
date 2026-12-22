import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forecast import config, data
from forecast.baseline import seasonal_naive
from forecast.evaluate import evaluation_origins, score
from forecast.split import chronological_split

MAPE_LIMIT = 25.0


def evaluate_station(station):
    frame = data.load_processed(station)
    bounds = chronological_split(len(frame))
    origins = evaluation_origins(bounds)
    results = {}
    for target in config.TARGETS:
        values = frame[target].to_numpy()
        results[target] = score(frame, target, seasonal_naive(values, origins), origins)
    return frame, bounds, results


def format_report(rows, split_lines):
    lines = [
        "# Бейзлайн: значение за аналогичный момент предыдущих суток",
        "",
        "Rolling-origin на test: каждая отметка test — старт прогноза на 12 шагов (24 ч). "
        "Заполненные и нулевые точки в MAPE не входят.",
        "",
        "## Границы выборок",
        "",
        *split_lines,
        "",
        f"## MAPE на test, % (порог ТЗ ≤ {MAPE_LIMIT:.0f}%)",
        "",
        "| Станция | Показатель | MAPE | ≤ 25% |",
        "|---|---|---|---|",
    ]
    for station, target, result in rows:
        mark = "да" if result["mape"] <= MAPE_LIMIT else "нет"
        lines.append(f"| {station} | {target} | {result['mape']:.2f} | {mark} |")

    horizons = [f"{(k + 1) * config.STEP_HOURS} ч" for k in range(config.HORIZON_STEPS)]
    lines += ["", "## MAPE по горизонтам, %", "",
              "У этого бейзлайна ошибка не зависит от горизонта: для любой целевой отметки он сравнивает "
              "её со значением ровно сутки назад. У RF ошибка будет расти с горизонтом.", "",
              "| Станция | Показатель | " + " | ".join(horizons) + " |",
              "|---|---|" + "---|" * len(horizons)]
    for station, target, result in rows:
        lines.append(f"| {station} | {target} | " + " | ".join(f"{v:.2f}" for v in result["per_horizon"]) + " |")
    return "\n".join(lines) + "\n"


def main():
    rows, split_lines = [], []
    for station in config.STATIONS:
        frame, bounds, results = evaluate_station(station)
        split_lines.append(
            f"- {station}: train {frame.index[0]:%Y-%m-%d} – {frame.index[bounds.validation_start - 1]:%Y-%m-%d}, "
            f"validation {frame.index[bounds.validation_start]:%Y-%m-%d} – {frame.index[bounds.test_start - 1]:%Y-%m-%d}, "
            f"test {frame.index[bounds.test_start]:%Y-%m-%d} – {frame.index[-1]:%Y-%m-%d}"
        )
        rows += [(station, target, results[target]) for target in config.TARGETS]
    report = format_report(rows, split_lines)
    (config.REPORTS_DIR / "baseline.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
