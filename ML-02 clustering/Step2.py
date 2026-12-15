# preprocess.py
# Step 2: Prepare household electricity data for clustering
#   2.1 Convert numeric columns, parse datetime, and drop missing values
#   2.2 Aggregate 1-minute data into daily behavior features
#       - power stats: mean, max, std, range, active_ratio
#       - voltage & sub-metering: avg_voltage, sub1_mean, sub2_mean, sub3_mean
#       - time pattern: day_avg, night_avg, day_night_ratio
# Input : results/power_raw.csv
# Output: results/power_features.csv

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

IN_DIR = "results"
OUT_DIR = "results"
IN_FILE = "power_raw.csv"
OUT_FILE = "power_features.csv"

NUM_COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

FEATURE_COLS = [
    "mean",
    "std",
    "min",
    "max",
    "range",
    "avg_voltage",
    "sub1_mean",
    "sub2_mean",
    "sub3_mean",
    "day_avg",
    "night_avg",
    "day_night_ratio",
]


def clean_data(df):
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    df = df.dropna(subset=["datetime", "Global_active_power", "Voltage"]).copy()
    df["date"] = df["datetime"].dt.date
    df["hour"] = df["datetime"].dt.hour
    return df


def extract_daily_features(df):
    daily = df.groupby("date").agg(
        mean=("Global_active_power", "mean"),
        std=("Global_active_power", "std"),
        min=("Global_active_power", "min"),
        max=("Global_active_power", "max"),
        avg_voltage=("Voltage", "mean"),
        sub1_mean=("Sub_metering_1", "mean"),
        sub2_mean=("Sub_metering_2", "mean"),
        sub3_mean=("Sub_metering_3", "mean"),
        minutes_count=("Global_active_power", "count"),
    )

    day_avg = (
        df[df["hour"].between(6, 17)]
        .groupby("date")["Global_active_power"]
        .mean()
        .rename("day_avg")
    )
    night_avg = (
        df[~df["hour"].between(6, 17)]
        .groupby("date")["Global_active_power"]
        .mean()
        .rename("night_avg")
    )

    daily = daily.join(day_avg).join(night_avg)
    daily = daily[daily["minutes_count"] >= 1200].copy()
    daily["std"] = daily["std"].fillna(0.0)
    daily["range"] = daily["max"] - daily["min"]
    daily["day_night_ratio"] = np.where(
        daily["night_avg"] > 0.01,
        daily["day_avg"] / daily["night_avg"],
        1.0,
    )

    daily = daily.dropna(subset=FEATURE_COLS).reset_index()
    daily["date"] = daily["date"].astype(str)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(daily[FEATURE_COLS])
    for i, col in enumerate(FEATURE_COLS):
        daily["scaled_" + col] = scaled[:, i]

    cols = ["date"] + FEATURE_COLS + ["scaled_" + c for c in FEATURE_COLS]
    return daily[cols]


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    raw = pd.read_csv(os.path.join(IN_DIR, IN_FILE), low_memory=False)
    print("Raw data:", raw.shape)

    clean = clean_data(raw)
    features = extract_daily_features(clean)

    out_path = os.path.join(OUT_DIR, OUT_FILE)
    features.to_csv(out_path, index=False)
    print("Feature table:", features.shape)
    print("Saved ->", out_path)