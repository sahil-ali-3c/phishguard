import argparse
import csv
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.app.services.ml.url_classifier import FEATURE_NAMES, build_feature_frame

LABELS = {
    "0": 0,
    "legitimate": 0,
    "benign": 0,
    "1": 1,
    "phishing": 1,
    "malicious": 1,
}


def load_samples(data_path: Path) -> list[tuple[str, int]]:
    samples = []
    with data_path.open(newline="", encoding="utf-8-sig") as data_file:
        reader = csv.DictReader(data_file)
        if not reader.fieldnames or not {"url", "label"}.issubset(reader.fieldnames):
            raise ValueError("Training CSV must contain 'url' and 'label' columns.")
        for line_number, row in enumerate(reader, start=2):
            url = (row.get("url") or "").strip()
            label_value = (row.get("label") or "").strip().lower()
            if not url or label_value not in LABELS:
                raise ValueError(
                    f"Invalid URL or label on CSV line {line_number}; "
                    "labels must be 0/1, legitimate/phishing, or benign/malicious."
                )
            samples.append((url, LABELS[label_value]))
    if not samples or {label for _, label in samples} != {0, 1}:
        raise ValueError("Training CSV must contain samples for both legitimate and phishing URLs.")
    return samples


def _host_group(url: str) -> str:
    normalized = url.strip()
    if normalized.startswith("//"):
        normalized = f"https:{normalized}"
    elif "://" not in normalized:
        normalized = f"https://{normalized}"
    hostname = (urlparse(normalized).hostname or "").lower()
    return hostname or url


def split_by_host(
    samples: list[tuple[str, int]],
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between 0 and 1.")
    groups = np.asarray([_host_group(url) for url, _ in samples])
    labels = np.asarray([label for _, label in samples])
    if len(set(groups)) < 2:
        raise ValueError("At least two distinct URL hosts are needed for validation.")
    splitter = GroupShuffleSplit(
        n_splits=50,
        test_size=validation_fraction,
        random_state=seed,
    )
    for train_indices, validation_indices in splitter.split(samples, labels, groups):
        train_labels = labels[train_indices]
        validation_labels = labels[validation_indices]
        if set(train_labels) == {0, 1} and set(validation_labels) == {0, 1}:
            return (
                [samples[index] for index in train_indices],
                [samples[index] for index in validation_indices],
            )
    raise ValueError(
        "Could not create a host-separated validation split containing both classes; "
        "provide more labeled hosts."
    )


def _features(samples: list[tuple[str, int]]):
    return build_feature_frame([url for url, _ in samples])


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "host_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=10000,
                    sublinear_tf=True,
                ),
                "host",
            ),
            (
                "path_query_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=10000,
                    sublinear_tf=True,
                ),
                "path_query",
            ),
            ("lexical_num", StandardScaler(), list(FEATURE_NAMES)),
        ]
    )
    classifier = VotingClassifier(
        estimators=[
            (
                "lr",
                LogisticRegression(
                    max_iter=1500,
                    C=2.0,
                    class_weight="balanced",
                ),
            ),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ],
        voting="soft",
        weights=[2, 1],
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the PhishGuard URL classifier.")
    parser.add_argument("--data", type=Path, required=True, help="CSV with url,label columns")
    parser.add_argument(
        "--extra-data",
        type=Path,
        nargs="*",
        default=[],
        help="Optional supplementary CSV files with url,label columns",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("backend/models/url_classifier.joblib"),
        help="Output model file",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()

    try:
        samples = load_samples(args.data)
        for extra_path in args.extra_data:
            if extra_path.is_file():
                samples.extend(load_samples(extra_path))
        training_samples, validation_samples = split_by_host(
            samples,
            validation_fraction=args.validation_fraction,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    train_labels = np.asarray([label for _, label in training_samples])
    model = build_pipeline()
    model.fit(_features(training_samples), train_labels)
    validation_labels = np.asarray([label for _, label in validation_samples])
    phishing_probabilities = model.predict_proba(_features(validation_samples))[:, 1]
    predictions = (phishing_probabilities >= 0.5).astype(int)
    metrics = {
        "validation ROC-AUC": roc_auc_score(validation_labels, phishing_probabilities),
        "validation precision": precision_score(validation_labels, predictions, zero_division=0),
        "validation recall": recall_score(validation_labels, predictions, zero_division=0),
        "validation F1": f1_score(validation_labels, predictions, zero_division=0),
        "validation Brier": brier_score_loss(validation_labels, phishing_probabilities),
    }

    try:
        import joblib
    except ImportError:
        parser.error("scikit-learn/joblib is required; install the project requirements first.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    final_model = build_pipeline()
    final_model.fit(_features(samples), np.asarray([label for _, label in samples]))
    joblib.dump(
        {"model": final_model, "features": FEATURE_NAMES, "pipeline_version": 2},
        args.output,
    )
    print(
        f"Training samples: {len(training_samples)}; "
        f"validation samples: {len(validation_samples)}; "
        f"total refit samples: {len(samples)}"
    )
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    print(f"Saved URL classifier to {args.output}")


if __name__ == "__main__":
    main()
