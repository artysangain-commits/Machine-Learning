"""Classify hourly household electricity use with a Decision Tree."""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             ConfusionMatrixDisplay, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "household_power_consumption.txt"
OUT = ROOT / "outputs"
FEATURES = ["Global_reactive_power", "Voltage", "Sub_metering_1",
            "Sub_metering_2", "Sub_metering_3", "Hour", "DayOfWeek",
            "Month", "IsWeekend"]
CLASSES = ["Low", "Medium", "High"]


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"ไม่พบไฟล์ข้อมูล: {path}\nดาวน์โหลดและวางไฟล์ตาม README.md")
    df = pd.read_csv(path, sep=";", na_values="?", low_memory=False)
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"],
                                    format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"]).set_index("Datetime")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def prepare(df: pd.DataFrame):
    # Average valid minute readings by hour; discard entirely missing hours.
    hourly = df.dropna().resample("h").mean().dropna()
    hourly["Hour"] = hourly.index.hour
    hourly["DayOfWeek"] = hourly.index.dayofweek
    hourly["Month"] = hourly.index.month
    hourly["IsWeekend"] = (hourly["DayOfWeek"] >= 5).astype(int)
    # Target is derived from active power; exclude it and near-duplicate intensity.
    hourly["Power_Level"] = pd.qcut(hourly["Global_active_power"], q=3,
                                    labels=CLASSES)
    return hourly


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA,
                        help="ตำแหน่ง household_power_consumption.txt")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    raw = load_data(args.data)
    data = prepare(raw)
    X, y = data[FEATURES], data["Power_Level"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = DecisionTreeClassifier(max_depth=12, min_samples_leaf=20,
                                   class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores = {"accuracy": accuracy_score(y_test, pred),
              "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
              "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
              "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
              "train_rows": len(X_train), "test_rows": len(X_test),
              "tree_depth": model.get_depth(), "leaves": model.get_n_leaves()}
    (OUT / "metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    pd.DataFrame(classification_report(y_test, pred, target_names=CLASSES,
                                       output_dict=True, zero_division=0)).T.to_csv(OUT / "classification_report.csv")
    pd.DataFrame({"actual": y_test.astype(str), "predicted": pred}, index=y_test.index).to_csv(OUT / "predictions.csv")
    pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False).to_csv(OUT / "feature_importance.csv", header=["importance"])
    disp = ConfusionMatrixDisplay(confusion_matrix(y_test, pred, labels=CLASSES), display_labels=CLASSES)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Decision Tree: confusion matrix (test set)")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=160); plt.close()
    plt.figure(figsize=(20, 10))
    plot_tree(model, feature_names=FEATURES, class_names=CLASSES, filled=True,
              rounded=True, max_depth=3, fontsize=8)
    plt.title("Decision Tree (first 3 levels)"); plt.tight_layout()
    plt.savefig(OUT / "tree_top_levels.png", dpi=160); plt.close()
    print("ผลทดสอบ:")
    print(json.dumps(scores, indent=2))
    print(f"บันทึกผลไว้ที่ {OUT}")


if __name__ == "__main__":
    main()
