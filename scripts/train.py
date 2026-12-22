import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forecast import config, data, train
from forecast.split import chronological_split


def format_tuning(all_results):
    lines = ["# Подбор параметров на validation", "",
             "MAPE на validation (2023-01-15 – 2023-05-26), %. Test в подборе не участвует. "
             "Показаны 3 лучшие конфигурации на каждую модель.", "",
             "| Станция | Показатель | n_estimators | max_depth | min_samples_leaf | MAPE val |",
             "|---|---|---|---|---|---|"]
    for (station, target), results in all_results.items():
        for row in results[:3]:
            lines.append(
                f"| {station} | {target} | {row['n_estimators']} | {row['max_depth']} "
                f"| {row['min_samples_leaf']} | {row['validation_mape']:.2f} |"
            )
    return "\n".join(lines) + "\n"


def main():
    all_results = {}
    for station in config.STATIONS:
        frame = data.load_processed(station)
        bounds = chronological_split(len(frame))
        for target in config.TARGETS:
            results = train.tune(frame, target, bounds)
            best = {key: results[0][key] for key in train.PARAM_GRID}
            model, columns = train.fit_final(frame, target, bounds, best)
            train.save_model(station, target, model, best, columns)
            all_results[(station, target)] = results
            print(station, target, best, round(results[0]["validation_mape"], 3), flush=True)
    (config.REPORTS_DIR / "tuning.md").write_text(format_tuning(all_results), encoding="utf-8")


if __name__ == "__main__":
    main()
