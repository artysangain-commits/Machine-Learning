import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from prepare_data import ROOT


def save_plot(name):
    plt.tight_layout()
    plt.savefig(ROOT / "_plot_result" / name, dpi=150, bbox_inches="tight")
    plt.close()


def plot_results(hourly, results, tuning, distributions, matrices):
    plt.figure(figsize=(12, 4))
    daily = hourly["Global_active_power"].resample("D").mean()
    plt.plot(daily.index, daily, linewidth=0.7)
    for split, color in [("validation", "orange"), ("test", "red")]:
        start = hourly.index[hourly["split"] == split][0]
        plt.axvline(start, color=color, linestyle="--", label=f"{split} starts")
    plt.ylabel("Daily mean active power (kW)")
    plt.title("Household consumption and chronological splits")
    plt.legend()
    save_plot("power_timeline.png")

    plt.figure(figsize=(9, 5))
    for (metric, weights), group in tuning.groupby(["metric", "weights"], sort=False):
        group = group.sort_values("k")
        plt.plot(group["k"], group["validation_macro_f1"] * 100,
                 marker="o", label=f"{metric}, {weights}")
    plt.xlabel("Number of neighbors (K)")
    plt.ylabel("Validation macro F1 (%)")
    plt.ylim(0, 100)
    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=100))
    plt.title("Next-hour classifier tuning on validation data")
    plt.xticks(tuning["k"].unique())
    plt.legend()
    save_plot("k_comparison.png")

    x = np.arange(len(results))
    plt.figure(figsize=(10, 5))
    knn_bars = plt.bar(x - 0.18, results["test_macro_f1"] * 100, 0.36, label="KNN")
    baseline_bars = plt.bar(x + 0.18, results["baseline_macro_f1"] * 100, 0.36,
                            label="Most frequent baseline")
    plt.bar_label(knn_bars, fmt="%.1f%%", padding=3)
    plt.bar_label(baseline_bars, fmt="%.1f%%", padding=3)
    plt.xticks(x, results["experiment"], rotation=12)
    plt.ylim(0, 100)
    plt.ylabel("Test macro F1 (%)")
    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=100))
    plt.title("Next-hour KNN compared with the majority-class baseline")
    plt.legend()
    save_plot("experiment_comparison.png")

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (classes, matrix) in matrices.items():
        ## Normalize by actual class: each non-empty row totals 100 percent.
        totals = matrix.sum(axis=1, keepdims=True)
        percentages = np.divide(matrix * 100.0, totals,
                                out=np.zeros_like(matrix, dtype=float), where=totals != 0)
        heatmap = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
        colorbar = fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Actual class (%)")
        colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        for row in range(len(classes)):
            for col in range(len(classes)):
                color = "white" if percentages[row, col] > 50 else "black"
                ax.text(col, row, f"{percentages[row, col]:.1f}%",
                        ha="center", va="center", color=color)
        ax.set_xticks(range(len(classes)), classes, rotation=20)
        ax.set_yticks(range(len(classes)), classes)
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"{name}\nRow-normalized (%)")
    save_plot("confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    table = distributions.pivot(index="split", columns="class", values="count")
    table = table.reindex(index=["train", "validation", "test"], columns=matrices["next_hour_three_quantiles"][0])
    (table.div(table.sum(axis=1), axis=0) * 100).plot.bar(stacked=True, ax=ax, rot=0)
    ax.set(title="Usage-level distribution by chronological split", ylabel="Class distribution (%)", xlabel="", ylim=(0, 100))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.legend(fontsize=8)
    save_plot("class_distribution.png")


def plot_flowchart():
    steps = ["Read minute-level electricity data", "Clean timestamps and missing values",
             "Aggregate to hours; keep hours with at least 45 valid minutes",
             "Build lagged features from earlier hours only",
             "Split chronologically: 60% train / 20% validation / 20% test",
             "Create Low / Medium / High labels from train-period power quantiles",
             "Tune K, voting weights and distance metric on validation macro F1",
             "Evaluate the selected model and majority baseline on test data",
             "Save metrics, predictions and charts"]
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, step in enumerate(steps):
        y = 0.95 - i * 0.108
        ax.text(0.5, y, step, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.7", facecolor="#e4f1fb", edgecolor="#336699"))
        if i < len(steps) - 1:
            ax.annotate("", xy=(0.5, y - 0.078), xytext=(0.5, y - 0.03),
                        arrowprops=dict(arrowstyle="->", color="#336699"))
    save_plot("workflow.png")
