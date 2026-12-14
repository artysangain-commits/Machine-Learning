# load_data.py
# ดาวน์โหลด dataset จาก Kaggle แล้วสร้าง results/eeg_raw.csv
import os, re
import kagglehub
import numpy as np
import pandas as pd

SLUG, OUT_DIR = "samnikolas/eeg-dataset", "results"
LABEL_COLS = ["label", "Label", "class", "Class", "target", "y", "valence", "arousal"]


def label_from_name(name):
    m = re.search(r"(?:label|class|target|y)[_-]?([A-Za-z0-9]+)", name, re.I)
    return m.group(1) if m else "unknown"


def load_csv(path):
    df, base = pd.read_csv(path), os.path.basename(path)
    lc = next((c for c in LABEL_COLS if c in df.columns), None)
    if lc:  # 1 แถว = 1 สัญญาณ
        cols = [c for c in df.select_dtypes(np.number).columns if c != lc]
        return [(f"{base}#row{i}", r[lc], r[cols].values.astype(float))
                for i, r in df.iterrows()]
    lbl = label_from_name(base)  # แต่ละคอลัมน์ = 1 สัญญาณ
    return [(f"{base}#{c}", lbl, df[c].values.astype(float))
            for c in df.select_dtypes(np.number).columns]


def load_npy(path):
    arr, base = np.load(path, allow_pickle=True), os.path.basename(path)
    lbl = label_from_name(base)
    if arr.ndim == 1:
        return [(base, lbl, arr.astype(float))]
    if arr.ndim == 2:  # (channels, samples)
        return [(f"{base}#ch{i}", lbl, a.astype(float)) for i, a in enumerate(arr)]
    if arr.ndim == 3:  # (trials, channels, samples)
        return [(f"{base}#t{t}_c{c}", lbl, arr[t, c].astype(float))
                for t in range(arr.shape[0]) for c in range(arr.shape[1])]
    return []


def load_txt(path):
    base = os.path.basename(path)
    try:
        return [(base, label_from_name(base), np.loadtxt(path).astype(float))]
    except Exception as e:
        print(f"Skip {path}: {e}")
        return []


LOADERS = {".csv": load_csv, ".npy": load_npy, ".txt": load_txt}


def build_raw_dataframe(root):
    rows = []
    for dp, _, names in os.walk(root):
        for n in sorted(names):
            ext = os.path.splitext(n)[1].lower()
            if ext in LOADERS:
                rows += LOADERS[ext](os.path.join(dp, n))
    if not rows:
        raise ValueError("ไม่พบข้อมูลสัญญาณที่อ่านได้ กรุณาตรวจสอบโครงสร้างไฟล์")

    n = min(len(s) for _, _, s in rows)  # ตัดให้ยาวเท่าสั้นสุด
    cols = ["file", "label"] + [f"x{i}" for i in range(n)]
    return pd.DataFrame([[f, l, *s[:n]] for f, l, s in rows], columns=cols)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    path = kagglehub.dataset_download(SLUG)
    print("Dataset path:", path)
    df = build_raw_dataframe(path)
    out = os.path.join(OUT_DIR, "eeg_raw.csv")
    df.to_csv(out, index=False)
    print("Saved ->", out, "| shape:", df.shape)