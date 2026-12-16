import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import BernoulliNB


DATASET_URL = (
    "https://www.kaggle.com/datasets/itachi9604/"
    "disease-symptom-description-dataset"
)
DATASET_LICENSE = "CC BY-SA 4.0"


def normalize(value):
    return " ".join(value.strip().replace("_", " ").split()).casefold()


def load_dataset(csv_path):
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        symptom_columns = [column for column in columns if column.startswith("Symptom_")]

        if "Disease" not in columns or not symptom_columns:
            raise ValueError(
                "Expected a CSV with a Disease column and Symptom_* columns."
            )

        unique_cases = {}
        source_rows = 0
        for row in reader:
            source_rows += 1
            disease = " ".join((row["Disease"] or "").split())
            features = tuple(
                sorted(
                    {
                        normalize(row[column] or "")
                        for column in symptom_columns
                        if (row[column] or "").strip()
                    }
                )
            )
            if not disease or not features:
                continue
            unique_cases[(disease, features)] = None

    if not unique_cases:
        raise ValueError("The dataset contains no usable disease/symptom rows.")

    labels = sorted({disease for disease, _ in unique_cases})
    vocabulary = sorted(
        {symptom for _, features in unique_cases for symptom in features}
    )
    symptom_indices = {symptom: index for index, symptom in enumerate(vocabulary)}
    X = np.zeros((len(unique_cases), len(vocabulary)), dtype=np.uint8)
    y = []
    groups = []

    for row_index, (disease, features) in enumerate(unique_cases):
        y.append(disease)
        groups.append("\x1f".join(features))
        for symptom in features:
            X[row_index, symptom_indices[symptom]] = 1

    return (
        X,
        np.asarray(y),
        np.asarray(groups),
        vocabulary,
        source_rows,
        len(unique_cases),
    )


def benchmark(X, y, groups):
    models = {
        "BernoulliNB": BernoulliNB(),
        "LogisticRegression": LogisticRegression(
            solver="liblinear",
            max_iter=1500,
            class_weight="balanced",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    metrics = {}

    for name, prototype in models.items():
        fold_metrics = []
        for train_indices, test_indices in splitter.split(X, y, groups):
            estimator = clone(prototype)
            estimator.fit(X[train_indices], y[train_indices])
            predictions = estimator.predict(X[test_indices])
            probabilities = estimator.predict_proba(X[test_indices])
            top_indices = np.argsort(probabilities, axis=1)[:, -3:]
            top_labels = estimator.classes_[top_indices]

            fold_metrics.append(
                {
                    "accuracy": accuracy_score(y[test_indices], predictions),
                    "macro_f1": f1_score(
                        y[test_indices],
                        predictions,
                        average="macro",
                        zero_division=0,
                    ),
                    "top_3_accuracy": np.mean(
                        [
                            actual in choices
                            for actual, choices in zip(y[test_indices], top_labels)
                        ]
                    ),
                }
            )

        metrics[name] = {
            metric: float(np.mean([fold[metric] for fold in fold_metrics]))
            for metric in fold_metrics[0]
        }

    selected_name = max(
        metrics,
        key=lambda name: (
            metrics[name]["macro_f1"],
            metrics[name]["top_3_accuracy"],
            metrics[name]["accuracy"],
        ),
    )
    return models, metrics, selected_name


def train(csv_path, output_path):
    X, y, groups, vocabulary, source_rows, unique_rows = load_dataset(csv_path)
    models, metrics, selected_name = benchmark(X, y, groups)
    final_model = clone(models[selected_name]).fit(X, y)

    artifact = {
        "model": final_model,
        "symptoms": vocabulary,
        "classes": list(final_model.classes_),
        "training": {
            "dataset_url": DATASET_URL,
            "dataset_license": DATASET_LICENSE,
            "source_rows": source_rows,
            "deduplicated_rows": unique_rows,
            "unique_symptom_patterns": len(set(groups)),
            "cross_validation": metrics,
            "selected_model": selected_name,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)

    print(f"Source rows: {source_rows}")
    print(f"Unique disease/symptom rows: {unique_rows}")
    print(f"Diseases: {len(final_model.classes_)}")
    print(f"Symptoms: {len(vocabulary)}")
    print("Five-fold cross-validation grouped by symptom pattern:")
    for name, scores in metrics.items():
        print(
            f"  {name}: accuracy={scores['accuracy']:.3f}, "
            f"macro-F1={scores['macro_f1']:.3f}, "
            f"top-3={scores['top_3_accuracy']:.3f}"
        )
    print(f"Selected prototype: {selected_name}")
    print(f"Saved separate candidate to: {output_path}")
    print("This candidate is not wired into app.py and is not clinically validated.")


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate an experimental symptom classifier."
    )
    parser.add_argument("csv_path", type=Path, help="Path to Kaggle dataset.csv")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("model_candidate.joblib"),
        help="Separate candidate model output path",
    )
    arguments = parser.parse_args()
    train(arguments.csv_path, arguments.output)


if __name__ == "__main__":
    main()
