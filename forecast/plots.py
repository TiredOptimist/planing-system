import io

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from forecast import config

LABELS = {"P_in": "Входное давление P_in, бар", "P_out": "Выходное давление P_out, бар"}


def plot_forecast(result):
    figure = Figure(figsize=(11, 7))
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(config.TARGETS), 1, sharex=True)
    measured = ~result.hourly["is_interpolated"]
    for axis, target in zip(axes, config.TARGETS):
        axis.plot(result.history.index, result.history[target], color="gray", label="История")
        if len(result.actual):
            axis.plot(result.actual.index, result.actual[target], color="black", label="Факт")
        axis.plot(result.hourly.index, result.hourly[target], color="tab:red", linestyle="--", label="Прогноз")
        axis.plot(result.hourly.index[measured], result.hourly[target][measured], "o", color="tab:red", markersize=4)
        axis.axvline(result.origin, color="tab:blue", linestyle=":", label="Начало прогноза")
        axis.set_ylabel(LABELS[target])
        axis.grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=8)
    axes[0].set_title(f"{result.station}: прогноз на 24 часа от {result.origin:%Y-%m-%d %H:%M}")
    figure.autofmt_xdate()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    return buffer.getvalue()
