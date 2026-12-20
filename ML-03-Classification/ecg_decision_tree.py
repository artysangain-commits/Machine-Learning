"""Train and evaluate a Decision Tree on Kaggle's MIT-BIH heartbeat CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree


ROOT = Path(__file__).resolve().parent
LABELS = {
    0: "N: Normal",
    1: "S: Supraventricular ectopic",
    2: "V: Ventricular ectopic",
    3: "F: Fusion",
    4: "Q: Unknown",
}
N_SAMPLES = 187


def read_heartbeat_csv(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read 187 signal values and the class label from the last CSV column."""
    raw = pd.read_csv(path, header=None)
    if raw.shape[1] != N_SAMPLES + 1:
        raise ValueError(
            f"{path.name} has {raw.shape[1]} columns; expected 187 ECG values + 1 label."
        )
    raw = raw.apply(pd.to_numeric, errors="coerce")
    labels = raw.iloc[:, -1]
    keep = labels.notna()
    features = raw.loc[keep].iloc[:, :-1].reset_index(drop=True)
    labels = labels.loc[keep].astype(int).reset_index(drop=True)
    return features, labels


def make_model() -> Pipeline:
    """Median-impute any missing signal values and fit a balanced decision tree."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "tree",
                DecisionTreeClassifier(
                    criterion="entropy",
                    max_depth=18,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def save_confusion_plot(matrix: np.ndarray, labels: list[str], path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Number of beats")
    threshold = matrix.max() / 2
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center",
                      color="white" if matrix[row, column] > threshold else "black")
    plt.title("Decision Tree: confusion matrix on the official test set")
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_xticks(range(len(labels)), labels=labels, rotation=25, ha="right")
    axis.set_yticks(range(len(labels)), labels=labels)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def save_tree_plot(model: Pipeline, path: Path) -> None:
    tree = model.named_steps["tree"]
    plt.figure(figsize=(24, 12))
    plot_tree(
        tree,
        feature_names=[f"sample_{i:03d}" for i in range(1, N_SAMPLES + 1)],
        class_names=[LABELS[i] for i in range(5)],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8,
    )
    plt.title("Decision Tree (first four levels shown)")
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def save_signal_examples(features: pd.DataFrame, labels: pd.Series, path: Path) -> None:
    figure, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
    x_axis = np.arange(1, N_SAMPLES + 1)
    for class_id, axis in enumerate(axes):
        row = int(np.flatnonzero(labels.to_numpy() == class_id)[0])
        axis.plot(x_axis, features.iloc[row].to_numpy(), linewidth=1.1)
        axis.set_title(LABELS[class_id])
        axis.set_ylabel("Amplitude")
    axes[-1].set_xlabel("Sample position in heartbeat segment")
    figure.suptitle("Example ECG heartbeat segments (one per class)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_ecg")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ecg_results")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "model")
    args = parser.parse_args()

    train_path = args.data_dir / "mitbih_train.csv"
    test_path = args.data_dir / "mitbih_test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Place mitbih_train.csv and mitbih_test.csv in "
            f"{args.data_dir}. Download the Kaggle heartbeat dataset; see README.md."
        )

    x_train, y_train = read_heartbeat_csv(train_path)
    x_test, y_test = read_heartbeat_csv(test_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Training rows: {len(y_train):,}; test rows: {len(y_test):,}")
    print("Training class counts:")
    class_counts = y_train.value_counts().sort_index()
    class_counts.index = [LABELS[int(label)] for label in class_counts.index]
    class_counts.index.name = "class"
    print(class_counts.to_string())

    model = make_model()
    model.fit(x_train, y_train)
    train_prediction = model.predict(x_train)
    prediction = model.predict(x_test)

    class_ids = list(range(5))
    class_names = [LABELS[i] for i in class_ids]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, prediction, labels=class_ids, average="macro", zero_division=0
    )
    accuracy = accuracy_score(y_test, prediction)
    metrics = pd.DataFrame(
        [
            {
                "model": "DecisionTreeClassifier",
                "train_accuracy": accuracy_score(y_train, train_prediction),
                "accuracy": accuracy,
                "precision_macro": precision,
                "recall_macro": recall,
                "f1_macro": f1,
                "max_depth": model.named_steps["tree"].get_depth(),
                "leaves": model.named_steps["tree"].get_n_leaves(),
                "train_rows": len(y_train),
                "test_rows": len(y_test),
            }
        ]
    )
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)

    report = classification_report(
        y_test,
        prediction,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(args.output_dir / "classification_report.csv")

    matrix = confusion_matrix(y_test, prediction, labels=class_ids)
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        args.output_dir / "confusion_matrix.csv"
    )
    save_confusion_plot(matrix, class_names, args.output_dir / "confusion_matrix.png")
    save_tree_plot(model, args.output_dir / "decision_tree_top_levels.png")
    save_signal_examples(x_train, y_train, args.output_dir / "example_heartbeats.png")

    importances = pd.Series(
        model.named_steps["tree"].feature_importances_,
        index=[f"sample_{i:03d}" for i in range(1, N_SAMPLES + 1)],
        name="importance",
    ).sort_values(ascending=False)
    importances.to_csv(args.output_dir / "feature_importance.csv")
    joblib.dump(model, args.model_dir / "ecg_decision_tree.joblib")

    print("\nTest metrics:")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved tables and plots to: {args.output_dir}")
    print(f"Saved model to: {args.model_dir / 'ecg_decision_tree.joblib'}")


if __name__ == "__main__":
    main()
