import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from forecast import config, data
from forecast.split import chronological_split

EDA_DIR = config.REPORTS_DIR / "eda"


def plot_full_series(station, frame, bounds):
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    for axis, target in zip(axes, config.TARGETS):
        axis.plot(frame.index, frame[target], linewidth=0.5)
        axis.axvline(frame.index[bounds.test_start], color="red", linestyle="--", label="начало test")
        axis.set_ylabel(f"{target}, бар")
    axes[0].set_title(f"{station}: полный ряд")
    axes[0].legend()
    fig.savefig(EDA_DIR / f"{station}_series.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_profiles(station, frame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for target in config.TARGETS:
        frame.groupby(frame.index.hour)[target].mean().plot(ax=axes[0], label=target)
        frame.groupby(frame.index.day_of_week)[target].mean().plot(ax=axes[1], label=target)
    axes[0].set(title="Среднее по часу суток", xlabel="час")
    axes[1].set(title="Среднее по дню недели (0 = Пн)", xlabel="день")
    axes[0].legend()
    fig.suptitle(station)
    fig.savefig(EDA_DIR / f"{station}_profiles.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_regimes(station, frame):
    fig, axis = plt.subplots(figsize=(6, 5))
    running = frame["GPAinwork"].fillna(0) > 0
    axis.scatter(frame.loc[~running, "P_in"], frame.loc[~running, "P_out"], s=2, label="ГПА стоят", alpha=0.4)
    axis.scatter(frame.loc[running, "P_in"], frame.loc[running, "P_out"], s=2, label="ГПА в работе", alpha=0.4)
    axis.set(title=f"{station}: P_in vs P_out", xlabel="P_in, бар", ylabel="P_out, бар")
    axis.legend(markerscale=5)
    fig.savefig(EDA_DIR / f"{station}_regimes.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def describe(station, frame):
    running = frame["GPAinwork"].fillna(0) > 0
    hourly = frame.groupby(frame.index.hour)[list(config.TARGETS)].mean()
    weekly = frame.groupby(frame.index.day_of_week)[list(config.TARGETS)].mean()
    yearly = frame.groupby(frame.index.year)[list(config.TARGETS)].mean()
    return {
        "running_share": round(float(running.mean()), 2),
        "switches_per_year": round(float(running.astype(int).diff().abs().sum() / 3), 1),
        "pin_range": f"{frame.P_in.min():.1f}-{frame.P_in.max():.1f}",
        "pout_range": f"{frame.P_out.min():.1f}-{frame.P_out.max():.1f}",
        "daily_swing_pin": round(float(hourly.P_in.max() - hourly.P_in.min()), 2),
        "weekly_swing_pin": round(float(weekly.P_in.max() - weekly.P_in.min()), 2),
        "yearly_means_pin": yearly.P_in.round(1).tolist(),
        "yearly_means_pout": yearly.P_out.round(1).tolist(),
        "std_pin": round(float(frame.P_in.std()), 2),
        "std_pout": round(float(frame.P_out.std()), 2),
    }


def main():
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    for station in config.STATIONS:
        frame = data.load_processed(station)
        bounds = chronological_split(len(frame))
        plot_full_series(station, frame, bounds)
        plot_profiles(station, frame)
        plot_regimes(station, frame)
        print(station, describe(station, frame))


if __name__ == "__main__":
    main()
