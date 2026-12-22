import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forecast import config, data


def format_report(summaries, anomalies):
    columns = list(next(iter(summaries.values())))
    lines = [
        "# Качество данных",
        "",
        "Данные за 2021-01-01 – 2023-12-31. В ТЗ указан период 2021–2024, данных за 2024 год нет.",
        "",
        "| Показатель | " + " | ".join(summaries) + " |",
        "|---|" + "---|" * len(summaries),
    ]
    for column in columns:
        lines.append(f"| {column} | " + " | ".join(str(s[column]) for s in summaries.values()) + " |")

    lines += ["", f"## Скачки давления > {data.ANOMALY_JUMP_BAR} бар за 2 ч (первые 10 на станцию)", ""]
    for station, jumps in anomalies.items():
        lines += [f"### {station} (всего {len(jumps)})", ""]
        lines.append("```\n" + jumps.head(10).round(2).to_string() + "\n```" if len(jumps) else "нет")
        lines.append("")
    return "\n".join(lines)


def main():
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summaries, anomalies = {}, {}
    for station in config.STATIONS:
        raw = data.load_raw(station)
        cleaned = data.clean(raw)
        cleaned.to_csv(data.processed_path(station))
        summaries[station] = data.quality_summary(raw, cleaned)
        anomalies[station] = data.find_anomalies(cleaned)
        print(station, summaries[station])
    (config.REPORTS_DIR / "data_quality.md").write_text(format_report(summaries, anomalies), encoding="utf-8")


if __name__ == "__main__":
    main()
