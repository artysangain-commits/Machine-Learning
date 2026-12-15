# plot_result.py
# Step 5: Read .csv results and save figures
# Input : results/*.csv
# Output: figures/*.png

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ไม่ต้องมีหน้าจอ
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR, FIG_DIR = Path("results"), Path("figures")
FS = 173.61
CMAP = plt.get_cmap("tab10")
SCALERS = ["standard", "minmax", "robust"]


def read(name, **kw):
    """อ่าน CSV; คืน None ถ้าไม่มีไฟล์หรือไฟล์ว่าง"""
    path = OUT_DIR / name
    if not path.exists():
        print(f"skip {name}: not found")
        return None
    df = pd.read_csv(path, **kw)
    return None if df.empty else df


def save(fig, name, title=None):
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


def scatter_pca(ax, df, col, prefix, title):
    for i, (key, sub) in enumerate(df.groupby(col)):
        ax.scatter(sub["pc1"], sub["pc2"], s=25, color=CMAP(i % 10), label=f"{prefix} {key}")
    ax.set(title=title, xlabel="PC1", ylabel="PC2")
    ax.legend(fontsize=8)


def plot_raw_signal():
    raw = read("eeg_raw.csv")
    if raw is None:
        return
    cols = [c for c in raw.columns if c.startswith("x")]
    if not cols:
        return
    t = np.arange(len(cols)) / FS
    n = min(5, len(raw))
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.2 * n), sharex=True, squeeze=False)
    for i, ax in enumerate(axes[:, 0]):
        row = raw.iloc[i]
        ax.plot(t, row[cols].to_numpy(float), color=CMAP(i % 10), linewidth=0.6)
        ax.set_title(f"{row['file']} (label={row['label']})", fontsize=9)
        ax.set_ylabel("Value")
    axes[-1, 0].set_xlabel("Time (s)")
    save(fig, "1_raw_signal.png")


def plot_feature_boxplot():
    feat = read("eeg_features.csv")
    if feat is None:
        return
    candidates = ["std", "line_length", "zero_cross", "log_delta", "log_alpha", "log_beta"]
    show = [c for c in candidates if c in feat.columns]
    if not show:
        return
    ncols = 3
    nrows = -(-len(show) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, col in zip(axes, show):
        ax.boxplot(feat[col].dropna().to_numpy(float))
        ax.set_title(col)
    for ax in axes[len(show):]:
        ax.axis("off")
    save(fig, "2_feature_boxplot.png", "Feature distribution across ECG samples")


def plot_elbow():
    elbow = read("elbow_result.csv")
    if elbow is None:
        return
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red")
    ax2.set_ylabel("Silhouette score", color="tab:red")
    save(fig, "3_elbow.png", "Elbow method and Silhouette score")


def plot_cluster_pca():
    res = read("cluster_result.csv")
    if res is None:
        return
    res["label"] = res["label"].astype(str)
    c_col = "cluster_main" if "cluster_main" in res.columns else "cluster_k5"

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    scatter_pca(axes[0], res, "label", "Label:", "True label in PCA space")
    scatter_pca(axes[1], res, c_col, "Cluster", f"K-Means result (k={res[c_col].nunique()})")
    save(fig, "4_cluster_pca_main.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter_pca(ax, res, "cluster_k2", "Cluster", "K-Means result (k=2)")
    save(fig, "5_cluster_pca_k2.png")


def plot_crosstab(file_name, title, out_name):
    ct = read(file_name, index_col=0)
    if ct is None:
        return
    vals = ct.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(vals, cmap="Blues", aspect="auto")
    ax.set_xticks(range(ct.shape[1]), [f"Cluster {c}" for c in ct.columns])
    ax.set_yticks(range(ct.shape[0]), [str(i) for i in ct.index])
    for (i, j), v in np.ndenumerate(vals):
        ax.text(j, i, f"{v}", ha="center", va="center",
                color="white" if v > vals.max() / 2 else "black")
    ax.set(xlabel="K-Means cluster", ylabel="True label", title=title)
    fig.colorbar(im)
    save(fig, out_name)


def plot_evaluation():
    ev = read("evaluation.csv")
    if ev is None:
        return
    metrics = ["silhouette", "ARI", "NMI", "purity"]
    n = len(ev)
    width = 0.8 / n
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (_, row) in enumerate(ev.iterrows()):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, row[metrics].to_numpy(float),
                      width, label=row["model"])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, metrics)
    ax.set_ylim(min(0, ev[metrics].min().min()), 1.05)
    ax.set(ylabel="Score", title="Clustering evaluation")
    ax.legend(fontsize=8)
    save(fig, "8_evaluation.png")


def plot_tuning_scaler_k():
    best = read("tuning_best_per_k.csv")
    if best is None:
        return
    metrics = {"silhouette": "Silhouette (no label)",
               "ARI_5class": "ARI vs labels",
               "purity_seizure": "Purity"}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (m, title) in zip(axes, metrics.items()):
        for j, scaler in enumerate(SCALERS):
            sub = best[best["scaler"] == scaler].sort_values("k")
            ax.plot(sub["k"], sub[m], "o-", color=CMAP(j), label=scaler)
        ax.set(title=title, xlabel="k", xticks=sorted(best["k"].unique()))
        ax.legend()
    save(fig, "9_tuning_scaler_k.png", "Tuning: effect of scaler and k")


def plot_tuning_params():
    t = read("tuning_result.csv")
    if t is None:
        return
    ks = sorted(t["k"].unique())
    k_target = ks[len(ks) // 2]  # k ตรงกลางที่มีอยู่จริงในผลจูน
    t = t[(t["scaler"] == "standard") & (t["k"] == k_target)]
    if t.empty:
        return
    params = ["init", "n_init", "max_iter", "algorithm"]
    fig, axes = plt.subplots(2, len(params), figsize=(16, 7))
    for i, p in enumerate(params):
        mean = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = mean.index.astype(str)
        for r, (col, color) in enumerate([("inertia", "tab:blue"), ("silhouette", "tab:red")]):
            axes[r, i].bar(names, mean[col], color=color)
            axes[r, i].set_title(f"{p} -> {col} (k={k_target})")
    save(fig, "10_tuning_params.png",
         "Tuning: average effect of each parameter (standard scaler)")


def plot_tuning_stability():
    st = read("tuning_stability.csv")
    if st is None:
        return
    groups = {
        f"{init}\nn_init={n}": st[(st["init"] == init) & (st["n_init"] == n)]
        for init in ["k-means++", "random"]
        for n in [1, 10, 20]
    }
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, col, title in zip(axes, ["inertia", "ARI_5class"],
                              ["Inertia over 10 random seeds", "ARI over 10 random seeds"]):
        ax.boxplot([g[col] for g in groups.values()], tick_labels=list(groups))
        ax.set_title(title)
    save(fig, "11_tuning_stability.png", "Tuning: stability of init and n_init")


if __name__ == "__main__":
    FIG_DIR.mkdir(exist_ok=True)
    plot_raw_signal()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k5.csv", "True label vs Cluster (main)", "6_crosstab_main.png")
    plot_crosstab("crosstab_k2.csv", "True label vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_evaluation()
    plot_tuning_scaler_k()
    plot_tuning_params()
    plot_tuning_stability()
    plot_crosstab("crosstab_tuned.csv", "True label vs Cluster (tuned)", "12_crosstab_tuned.png")
    print("Saved all figures in folder:", FIG_DIR)
