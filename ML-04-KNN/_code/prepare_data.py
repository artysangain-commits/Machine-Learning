from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "active_power_lag_1h", "active_power_mean_previous_3h",
    "active_power_lag_24h", "reactive_power_lag_1h",
    "sub_metering_total_lag_1h", "voltage_lag_1h",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
]


def prepare_data():
    """Build a next-hour classification table using only measurements from before that hour."""
    path = ROOT / "_data" / "household_power_consumption.txt"
    data = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False)
    raw_rows = len(data)
    dates = pd.to_datetime(
        data["Date"] + " " + data["Time"],
        format="%d/%m/%Y %H:%M:%S", errors="coerce",
    )
    values = data.drop(columns=["Date", "Time"]).apply(pd.to_numeric, errors="coerce")
    values.isna().sum().rename("missing_rows").to_csv(ROOT / "_evaluation" / "missing_values.csv")
    values.index = dates
    invalid_dates = int(values.index.isna().sum())
    values = values.loc[values.index.notna()].sort_index()
    duplicates = int(values.index.duplicated().sum())
    values = values.loc[~values.index.duplicated(keep="first")]

    hourly = values.resample("h").mean()
    hourly["valid_minutes"] = values["Global_active_power"].resample("h").count()
    total_hours = len(hourly)
    hourly["target_active_power"] = hourly["Global_active_power"]

    # Every energy input is shifted: features for hour t use observations before t.
    hourly["active_power_lag_1h"] = hourly["Global_active_power"].shift(1)
    hourly["active_power_mean_previous_3h"] = hourly["Global_active_power"].shift(1).rolling(3, min_periods=3).mean()
    hourly["active_power_lag_24h"] = hourly["Global_active_power"].shift(24)
    hourly["reactive_power_lag_1h"] = hourly["Global_reactive_power"].shift(1)
    hourly["sub_metering_total_lag_1h"] = hourly[[
        "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"
    ]].sum(axis=1, min_count=1).shift(1)
    hourly["voltage_lag_1h"] = hourly["Voltage"].shift(1)
    hourly["hour_sin"] = np.sin(2 * np.pi * hourly.index.hour / 24)
    hourly["hour_cos"] = np.cos(2 * np.pi * hourly.index.hour / 24)
    hourly["weekday_sin"] = np.sin(2 * np.pi * hourly.index.dayofweek / 7)
    hourly["weekday_cos"] = np.cos(2 * np.pi * hourly.index.dayofweek / 7)
    hourly = hourly.loc[hourly["valid_minutes"] >= 45].dropna(
        subset=["target_active_power", *FEATURES]
    ).copy()
    hourly.index.name = "timestamp"

    train_end = int(len(hourly) * 0.6)
    validation_end = int(len(hourly) * 0.8)
    hourly["split"] = "test"
    hourly.iloc[:train_end, hourly.columns.get_loc("split")] = "train"
    hourly.iloc[train_end:validation_end, hourly.columns.get_loc("split")] = "validation"
    hourly.to_csv(ROOT / "_result" / "hourly_data.csv")
    quality = {
        "raw_rows": raw_rows, "invalid_timestamps": invalid_dates,
        "duplicate_timestamps": duplicates, "total_hours": total_hours,
        "excluded_hours_after_lag_features": total_hours - len(hourly),
        "retained_hours": len(hourly),
    }
    pd.Series(quality, name="value").to_csv(ROOT / "_evaluation" / "data_quality.csv")
    splits = hourly.groupby("split").apply(
        lambda part: pd.Series({"rows": len(part), "start": part.index.min(),
                                "end": part.index.max()}), include_groups=False)
    splits.to_csv(ROOT / "_evaluation" / "data_splits.csv")
    return hourly
