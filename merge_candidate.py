import argparse
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.naive_bayes import BernoulliNB

from merged_classifier import MergedBernoulliNB
from train_candidate import DATASET_LICENSE, DATASET_URL, load_dataset, normalize


LABEL_ALIASES = {
    "bronchial asthma": "asthma",
    "chicken pox": "chickenpox",
    "dengue": "dengue fever",
    "dimorphic hemmorhoids piles": "hemorrhoids",
    "gerd": "gastroesophageal reflux disease gerd",
    "osteoarthristis": "osteoarthritis",
    "typhoid": "typhoid fever",
    "vertigo paroymsal positional vertigo": (
        "benign paroxysmal positional vertical bppv"
    ),
}
LABEL_CORRECTIONS = {
    "peptic ulcer diseae": "peptic ulcer disease",
}


def normalize_label(value):
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def canonicalize_label(value, existing_by_normalized):
    normalized = normalize_label(value)
    if normalized in existing_by_normalized:
        return existing_by_normalized[normalized]

    alias = LABEL_ALIASES.get(normalized)
    if alias:
        if alias not in existing_by_normalized:
            raise ValueError(f"Alias target is missing from base model: {alias}")
        return existing_by_normalized[alias]

    return LABEL_CORRECTIONS.get(normalized, " ".join(value.split()).casefold())


def merge_model(base_model, base_symptoms, candidate_csv):
    if not isinstance(base_model, BernoulliNB):
        raise TypeError("The base model must be a fitted BernoulliNB.")

    base_classes = [str(label) for label in base_model.classes_]
    base_by_normalized = {}
    for label in base_classes:
        normalized = normalize_label(label)
        if normalized in base_by_normalized:
            raise ValueError(f"Ambiguous base disease label: {normalized}")
        base_by_normalized[normalized] = label

    if base_model.feature_count_.shape != (
        len(base_classes),
        len(base_symptoms),
    ):
        raise ValueError("The base model's features do not match symptoms.json.")

    candidate_X, candidate_y, _, candidate_vocabulary, source_rows, _ = load_dataset(
        candidate_csv
    )
    base_feature_keys = [normalize(symptom) for symptom in base_symptoms]
    if len(set(base_feature_keys)) != len(base_feature_keys):
        raise ValueError("Base symptom vocabulary contains ambiguous duplicates.")

    combined_symptoms = list(base_symptoms)
    combined_feature_index = {
        key: index for index, key in enumerate(base_feature_keys)
    }
    for symptom in candidate_vocabulary:
        key = normalize(symptom)
        if key not in combined_feature_index:
            combined_feature_index[key] = len(combined_symptoms)
            combined_symptoms.append(key)

    candidate_feature_indices = [
        combined_feature_index[normalize(symptom)]
        for symptom in candidate_vocabulary
    ]
    base_feature_indices = [
        combined_feature_index[key] for key in base_feature_keys
    ]

    cases = {}
    for row_index, label in enumerate(candidate_y):
        canonical_label = canonicalize_label(str(label), base_by_normalized)
        features = tuple(np.flatnonzero(candidate_X[row_index]))
        cases[(canonical_label, features)] = None
    candidate_cases = list(cases)

    classes = sorted(
        set(base_classes) | {label for label, _ in candidate_cases}
    )
    class_index = {label: index for index, label in enumerate(classes)}
    feature_shape = (len(classes), len(combined_symptoms))
    positive_counts = np.zeros(feature_shape, dtype=float)
    observation_counts = np.zeros(feature_shape, dtype=float)
    class_counts = np.zeros(len(classes), dtype=float)

    for old_index, label in enumerate(base_classes):
        new_index = class_index[label]
        old_count = float(base_model.class_count_[old_index])
        class_counts[new_index] += old_count
        positive_counts[new_index, base_feature_indices] += (
            base_model.feature_count_[old_index]
        )
        observation_counts[new_index, base_feature_indices] += old_count

    effective_support = float(np.median(base_model.class_count_))
    candidate_class_counts = Counter(label for label, _ in candidate_cases)
    candidate_feature_values = {
        (label, features): {
            candidate_feature_indices[index]
            for index in features
        }
        for label, features in candidate_cases
    }
    for label, features in candidate_cases:
        new_index = class_index[label]
        row_weight = effective_support / candidate_class_counts[label]
        class_counts[new_index] += row_weight
        active_features = candidate_feature_values[(label, features)]
        observation_counts[new_index, candidate_feature_indices] += row_weight
        if active_features:
            positive_counts[new_index, list(active_features)] += row_weight

    alpha = float(base_model.alpha)
    probabilities = np.full(feature_shape, 0.5, dtype=float)
    observed = observation_counts > 0
    probabilities[observed] = (
        positive_counts[observed] + alpha
    ) / (observation_counts[observed] + 2 * alpha)
    feature_log_prob = np.log(probabilities)
    class_log_prior = np.log(class_counts / class_counts.sum())

    merged_model = MergedBernoulliNB(
        classes,
        feature_log_prob,
        class_log_prior,
        len(combined_symptoms),
    )
    merged_model.training_info = {
        "base_diseases": len(base_classes),
        "candidate_diseases": len(set(candidate_y)),
        "merged_diseases": len(classes),
        "source_rows": source_rows,
        "deduplicated_candidate_rows": len(candidate_cases),
        "candidate_effective_support_per_disease": effective_support,
        "dataset_url": DATASET_URL,
        "dataset_license": DATASET_LICENSE,
    }
    return merged_model, combined_symptoms, classes, base_classes


def main():
    parser = argparse.ArgumentParser(
        description="Merge a symptom dataset into the existing disease model."
    )
    parser.add_argument("csv_path", type=Path, help="Path to Kaggle dataset.csv")
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("model_merged.pkl"),
        help="Separate merged model output path",
    )
    parser.add_argument(
        "--symptoms-output",
        type=Path,
        default=Path("symptoms_merged.json"),
        help="Merged symptom vocabulary output path",
    )
    arguments = parser.parse_args()

    base_dir = Path(__file__).parent
    base_model = joblib.load(base_dir / "model.pkl")
    base_symptoms = json.loads(
        (base_dir / "symptoms.json").read_text(encoding="utf-8")
    )
    merged_model, symptoms, classes, base_classes = merge_model(
        base_model,
        base_symptoms,
        arguments.csv_path,
    )

    probe = np.zeros((1, len(symptoms)), dtype=np.uint8)
    probabilities = merged_model.predict_proba(probe)
    if probabilities.shape != (1, len(classes)) or not np.isclose(
        probabilities.sum(), 1.0
    ):
        raise RuntimeError("Merged model failed its probability-shape check.")

    arguments.model_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.symptoms_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(merged_model, arguments.model_output)
    arguments.symptoms_output.write_text(
        json.dumps(symptoms, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    added_classes = sorted(set(classes) - set(base_classes))
    print(f"Diseases before merge: {len(base_classes)}")
    print(f"Diseases after merge: {len(classes)}")
    print(f"New disease labels: {len(added_classes)}")
    print(f"Symptoms before merge: {len(base_symptoms)}")
    print(f"Symptoms after merge: {len(symptoms)}")
    print(f"Effective training support per candidate disease: "
          f"{merged_model.training_info['candidate_effective_support_per_disease']:.1f}")
    print("New labels: " + ", ".join(added_classes))
    print(f"Saved merged model to: {arguments.model_output}")
    print(f"Saved merged symptom vocabulary to: {arguments.symptoms_output}")
    print("Merged scores are experimental and are not calibrated medical probabilities.")


if __name__ == "__main__":
    main()
