# evaluation.py
# ประเมินคุณภาพการจัดกลุ่มและเทียบกับ label
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

OUT_DIR = "results"


def purity(y_true, y_pred):
    return pd.crosstab(y_pred, y_true).max(axis=1).sum() / len(y_true) if len(y_true) else 0.0


def evaluate(X, y, pred, name):
    multi = y.nunique() > 1
    return {
        "model": name,
        "silhouette": silhouette_score(X, pred) if 1 < pred.nunique() < len(X) else 0.0,
        "ARI": adjusted_rand_score(y, pred) if multi else 0.0,
        "NMI": normalized_mutual_info_score(y, pred) if multi else 0.0,
        "purity": float(purity(y, pred)),
    }


if __name__ == "__main__":
    feat = pd.read_csv(f"{OUT_DIR}/eeg_features.csv")
    res = pd.read_csv(f"{OUT_DIR}/cluster_result.csv")

    cols = [c for c in feat.columns if c not in ("file", "label", "mean")]
    X = StandardScaler().fit_transform(feat[cols])
    y = res["label"].astype(str)

    ev = pd.DataFrame([
        evaluate(X, y, res["cluster_main"], "KMeans (main)"),
        evaluate(X, y, res["cluster_k2"], "KMeans (k=2)"),
    ])
    ev.to_csv(f"{OUT_DIR}/evaluation.csv", index=False)
    pd.crosstab(y, res["cluster_main"]).to_csv(f"{OUT_DIR}/crosstab_k5.csv")
    pd.crosstab(y, res["cluster_k2"]).to_csv(f"{OUT_DIR}/crosstab_k2.csv")

    print(ev.to_string(index=False))
    print("Saved -> results/evaluation.csv, crosstab_k5.csv, crosstab_k2.csv")