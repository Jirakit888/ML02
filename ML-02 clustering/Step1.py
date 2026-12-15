# load_data.py
# Step 1: Load raw household electric power consumption data
# Input: household_power_consumption.txt (1-minute sampling, separated by ';')
# Output: results/power_raw.csv

import os
import pandas as pd

DATA_FILE = "household_power_consumption.txt"
OUT_DIR = "results"
OUT_FILE = "power_raw.csv"
SEP = ";"


def load_one_file(path):
    # read text file delimited by ';' into a DataFrame
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_csv(path, sep=SEP, low_memory=False)
    return df


def load_all_data():
    df = load_one_file(DATA_FILE)
    print("Loaded file:", DATA_FILE, "| rows:", len(df), "| cols:", len(df.columns))
    return df


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_all_data()
    print("Data shape:", df.shape)
    print("Columns:", list(df.columns))

    out_path = os.path.join(OUT_DIR, OUT_FILE)
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)