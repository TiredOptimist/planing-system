import pandas as pd

from forecast import config

RAW_COLUMNS = ["DateTime", "P_in", "P_out", "GPAinwork", "Tnv"]
MAX_FFILL_STEPS = 3
ANOMALY_JUMP_BAR = 5.0


def raw_path(station):
    return config.RAW_DATA_DIR / f"{station}P_in_out.csv"


def processed_path(station):
    return config.PROCESSED_DATA_DIR / f"{station}.csv"


def load_raw(station):
    frame = pd.read_csv(
        raw_path(station),
        sep=";",
        decimal=",",
        na_values="NULL",
        encoding="utf-8-sig",
        usecols=RAW_COLUMNS,
    )
    frame["DateTime"] = pd.to_datetime(frame["DateTime"])
    return frame


def clean(raw):
    frame = (
        raw.drop_duplicates(subset="DateTime")
        .sort_values("DateTime")
        .set_index("DateTime")
    )
    for column in config.TARGETS:
        frame.loc[frame[column] <= 0, column] = float("nan")

    frame = frame.asfreq(f"{config.STEP_HOURS}h")
    missing = frame[list(config.TARGETS)].isna().any(axis=1)
    frame = frame.ffill(limit=MAX_FFILL_STEPS)
    still_missing = frame[list(config.TARGETS)].isna().any(axis=1)
    frame["is_filled"] = missing & ~still_missing
    return frame


def find_anomalies(frame, threshold=ANOMALY_JUMP_BAR):
    jumps = frame[list(config.TARGETS)].diff().abs()
    return jumps[(jumps > threshold).any(axis=1)]


def quality_summary(raw, cleaned):
    return {
        "rows_raw": len(raw),
        "period": f"{cleaned.index.min():%Y-%m-%d} - {cleaned.index.max():%Y-%m-%d}",
        "duplicates": int(raw["DateTime"].duplicated().sum()),
        "null_p": int(raw[list(config.TARGETS)].isna().any(axis=1).sum()),
        "nonpositive_p": int((raw[list(config.TARGETS)] <= 0).any(axis=1).sum()),
        "grid_rows": len(cleaned),
        "gap_rows_added": len(cleaned) - raw["DateTime"].nunique(),
        "filled_points": int(cleaned["is_filled"].sum()),
        "unfilled_nan_rows": int(cleaned[list(config.TARGETS)].isna().any(axis=1).sum()),
        "anomaly_jumps": len(find_anomalies(cleaned)),
        "share_pin_equals_pout": round(float((cleaned["P_in"] == cleaned["P_out"]).mean()), 3),
    }


def load_processed(station):
    frame = pd.read_csv(processed_path(station), index_col="DateTime", parse_dates=True)
    frame.index.freq = f"{config.STEP_HOURS}h"
    return frame
