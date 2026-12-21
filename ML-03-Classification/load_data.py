from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "household_power_consumption.txt"
CSV_DIR = ROOT / "result_csv"

def load_data(path=DATA_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See README.md to download the dataset.")
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"]).set_index("Datetime")
    return df.apply(pd.to_numeric, errors="coerce")

def main():
    CSV_DIR.mkdir(exist_ok=True)
    df = load_data()
    summary = pd.DataFrame({"dtype": df.dtypes.astype(str), "count": df.count(), "missing": df.isna().sum(), "mean": df.mean(), "std": df.std()})
    summary.to_csv(CSV_DIR / "01_data_summary.csv")
    df.head(20).to_csv(CSV_DIR / "01_data_head.csv")
    print(f"Loaded {len(df):,} minute rows; saved summary in {CSV_DIR}")

if __name__ == "__main__": main()
