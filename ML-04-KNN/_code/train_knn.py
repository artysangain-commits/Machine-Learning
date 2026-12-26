import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_data import FEATURES, ROOT


K_VALUES = [3, 5, 7, 11, 15, 21]
WEIGHTS = ["uniform", "distance"]
METRICS = ["euclidean", "manhattan"]


def run_experiments(hourly):
    train = hourly.loc[hourly["split"] == "train"]
    validation = hourly.loc[hourly["split"] == "validation"]
    test = hourly.loc[hourly["split"] == "test"]

    # Usage classes are defined from the training period only.
    cuts = train["target_active_power"].quantile([1 / 3, 2 / 3]).tolist()
    classes = ["Low", "Medium", "High"]
    labels = pd.cut(hourly["target_active_power"], [-np.inf, *cuts, np.inf],
                    labels=classes, right=False).astype(str)
    y_train = labels.loc[train.index]
    y_validation = labels.loc[validation.index]
    y_test = labels.loc[test.index]

    pd.DataFrame([
        {"class_boundary": 1, "power_kw": cuts[0]},
        {"class_boundary": 2, "power_kw": cuts[1]},
    ]).to_csv(ROOT / "_evaluation" / "label_thresholds.csv", index=False)
    distributions = []
    for split_name, part in [("train", train), ("validation", validation), ("test", test)]:
        counts = labels.loc[part.index].value_counts()
        for label in classes:
            distributions.append({"split": split_name, "class": label,
                                  "count": int(counts.get(label, 0))})
    distributions = pd.DataFrame(distributions)
    distributions.to_csv(ROOT / "_evaluation" / "class_distribution.csv", index=False)

    tuning = []
    best_key = None
    best_model = None
    best_params = None
    for metric in METRICS:
        for weights in WEIGHTS:
            for k in K_VALUES:
                model = make_pipeline(
                    SimpleImputer(strategy="median"), StandardScaler(),
                    KNeighborsClassifier(n_neighbors=k, weights=weights,
                                         metric=metric, n_jobs=1),
                )
                model.fit(train[FEATURES], y_train)
                guess = model.predict(validation[FEATURES])
                macro_f1 = f1_score(y_validation, guess, labels=classes,
                                    average="macro", zero_division=0)
                tuning.append({"k": k, "weights": weights, "metric": metric,
                               "validation_macro_f1": macro_f1,
                               "validation_accuracy": accuracy_score(y_validation, guess)})
                key = (macro_f1, -k, weights == "distance", metric == "manhattan")
                if best_key is None or key > best_key:
                    best_key, best_model = key, model
                    best_params = {"best_k": k, "weights": weights, "metric": metric}

    tuning = pd.DataFrame(tuning)
    tuning.to_csv(ROOT / "_evaluation" / "k_comparison.csv", index=False)
    prediction = best_model.predict(test[FEATURES])
    baseline = DummyClassifier(strategy="most_frequent").fit(train[FEATURES], y_train)
    baseline_prediction = baseline.predict(test[FEATURES])
    test_macro_f1 = f1_score(y_test, prediction, labels=classes,
                             average="macro", zero_division=0)
    results = pd.DataFrame([{
        "experiment": "next_hour_three_quantiles", "classes": 3,
        **best_params, "validation_macro_f1": best_key[0],
        "test_accuracy": accuracy_score(y_test, prediction),
        "test_macro_f1": test_macro_f1,
        "test_weighted_f1": f1_score(y_test, prediction, labels=classes,
                                     average="weighted", zero_division=0),
        "baseline_accuracy": accuracy_score(y_test, baseline_prediction),
        "baseline_macro_f1": f1_score(y_test, baseline_prediction, labels=classes,
                                      average="macro", zero_division=0),
    }])
    results.to_csv(ROOT / "_evaluation" / "experiment_summary.csv", index=False)
    report = classification_report(y_test, prediction, labels=classes,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(ROOT / "_evaluation" / "three_quantiles_report.csv")
    matrix = confusion_matrix(y_test, prediction, labels=classes)
    pd.DataFrame(matrix, index=classes, columns=classes).rename_axis("actual").to_csv(
        ROOT / "_evaluation" / "three_quantiles_confusion_matrix.csv")
    predictions = pd.DataFrame({
        "target_active_power_kw": test["target_active_power"],
        "actual_class": y_test,
        "predicted_class": prediction,
        "baseline_prediction": baseline_prediction,
    }, index=test.index)
    predictions.to_csv(ROOT / "_result" / "test_predictions.csv")
    print(f"next-hour three-class KNN: K={best_params['best_k']}, "
          f"weights={best_params['weights']}, metric={best_params['metric']}, "
          f"test macro F1={test_macro_f1:.4f}")
    return results, tuning, distributions, {"next_hour_three_quantiles": (classes, matrix)}
