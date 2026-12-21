from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from load_data import load_data

ROOT = Path(__file__).resolve().parent
CSV_DIR = ROOT / "result_csv"
FEATURES = ["Global_reactive_power", "Voltage", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3", "Hour", "DayOfWeek", "Month", "IsWeekend"]
CLASSES = ["Low", "Medium", "High"]

def prepare(df):
    df = df.dropna().resample("h").mean().dropna()
    df["Hour"] = df.index.hour
    df["DayOfWeek"] = df.index.dayofweek
    df["Month"] = df.index.month
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
    df["Power_Level"] = pd.qcut(df["Global_active_power"], q=3, labels=CLASSES)
    return df

def main():
    CSV_DIR.mkdir(exist_ok=True)
    data = prepare(load_data())
    data.to_csv(CSV_DIR / "03_hourly_data.csv")
    X, y = data[FEATURES], data["Power_Level"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    pd.concat([Xtr, ytr], axis=1).to_csv(CSV_DIR / "train_data.csv")
    pd.concat([Xte, yte], axis=1).to_csv(CSV_DIR / "test_data.csv")
    pd.DataFrame({"train": ytr.value_counts().sort_index(), "test": yte.value_counts().sort_index()}).to_csv(CSV_DIR / "03_class_counts.csv")
    bins = pd.qcut(data["Global_active_power"], q=3, retbins=True)[1]
    pd.DataFrame({"class": CLASSES, "min_kW": bins[:-1], "max_kW": bins[1:]}).to_csv(CSV_DIR / "03_class_thresholds.csv", index=False)
    print(f"Prepared {len(data):,} hourly rows; train {len(Xtr):,}, test {len(Xte):,}")

if __name__ == "__main__": main()
