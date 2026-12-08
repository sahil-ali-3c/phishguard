import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from backend.app.services.ml.url_classifier import FEATURE_NAMES, build_feature_frame
from training.train_image_model import collect_samples, make_dataset, split_by_site
from training.train_url_model import load_samples, split_by_host


def _print_metrics(title: str, y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> np.ndarray:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    print(f"\n=== {title} (n={len(y_true)}, threshold={threshold:.2f}) ===")
    print(f"ROC-AUC   : {roc_auc_score(y_true, probabilities):.4f}")
    print(f"PR-AUC    : {average_precision_score(y_true, probabilities):.4f}")
    print(f"Accuracy  : {accuracy_score(y_true, predictions):.4f}")
    print(f"Precision : {precision_score(y_true, predictions, zero_division=0):.4f}")
    print(f"Recall    : {recall_score(y_true, predictions, zero_division=0):.4f}")
    print(f"F1 Score  : {f1_score(y_true, predictions, zero_division=0):.4f}")
    print(f"Confusion : TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    return predictions


def evaluate_url_model(
    data_path: Path,
    extra_data_path: Path | None,
    model_path: Path,
    threshold: float,
    show_errors: int,
) -> None:
    if not model_path.is_file():
        print(f"[URL] Model not found at {model_path}; skipping.")
        return

    samples = load_samples(data_path)
    if extra_data_path is not None and extra_data_path.is_file():
        samples.extend(load_samples(extra_data_path))
    _, validation_samples = split_by_host(samples)

    bundle = joblib.load(model_path)
    if bundle.get("features") != FEATURE_NAMES:
        raise RuntimeError(f"Incompatible URL feature metadata in {model_path}")
    model = bundle["model"]

    features = build_feature_frame([url for url, _ in validation_samples])
    y_true = np.asarray([label for _, label in validation_samples])
    probabilities = model.predict_proba(features)[:, 1]
    predictions = _print_metrics("URL Classifier (Host-Split Validation)", y_true, probabilities, threshold)

    if show_errors > 0:
        false_positives = [
            (probabilities[i], validation_samples[i][0])
            for i in range(len(validation_samples))
            if y_true[i] == 0 and predictions[i] == 1
        ]
        false_negatives = [
            (probabilities[i], validation_samples[i][0])
            for i in range(len(validation_samples))
            if y_true[i] == 1 and predictions[i] == 0
        ]
        false_positives.sort(reverse=True)
        false_negatives.sort()
        if false_positives:
            print(f"Top false positives (legitimate flagged as phishing):")
            for prob, url in false_positives[:show_errors]:
                print(f"  p={prob:.3f}  {url[:100]}")
        if false_negatives:
            print(f"Top false negatives (phishing missed):")
            for prob, url in false_negatives[:show_errors]:
                print(f"  p={prob:.3f}  {url[:100]}")


def evaluate_image_model(
    data_dir: Path,
    model_path: Path,
    threshold: float,
    show_errors: int,
    batch_size: int,
) -> None:
    if not model_path.is_file():
        print(f"[IMAGE] Model not found at {model_path}; skipping.")
        return
    if not data_dir.is_dir():
        print(f"[IMAGE] Dataset directory not found at {data_dir}; skipping.")
        return

    import tensorflow as tf
    from tensorflow import keras

    parser = argparse.ArgumentParser()
    _, samples, _ = collect_samples(data_dir, parser)
    _, validation_samples = split_by_site(samples)
    dataset = make_dataset(tf, validation_samples, batch_size, shuffle=False)
    model = keras.models.load_model(model_path, compile=False)

    probabilities = model.predict(dataset, verbose=0).reshape(-1)
    y_true = np.asarray([label for _, label in validation_samples])
    predictions = _print_metrics("Screenshot Classifier (Site-Split Validation)", y_true, probabilities, threshold)

    if show_errors > 0:
        false_positives = [
            (probabilities[i], str(validation_samples[i][0]))
            for i in range(len(validation_samples))
            if y_true[i] == 0 and predictions[i] == 1
        ]
        false_negatives = [
            (probabilities[i], str(validation_samples[i][0]))
            for i in range(len(validation_samples))
            if y_true[i] == 1 and predictions[i] == 0
        ]
        false_positives.sort(reverse=True)
        false_negatives.sort()
        if false_positives:
            print("Top screenshot false positives:")
            for prob, path in false_positives[:show_errors]:
                print(f"  p={prob:.3f}  {path}")
        if false_negatives:
            print("Top screenshot false negatives:")
            for prob, path in false_negatives[:show_errors]:
                print(f"  p={prob:.3f}  {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PhishGuard URL and screenshot models.")
    parser.add_argument("--url-data", type=Path, default=Path("dataset/url-dataset/urls.csv"))
    parser.add_argument("--url-extra-data", type=Path, default=Path("dataset/url-dataset/modern_urls.csv"))
    parser.add_argument("--url-model", type=Path, default=Path("backend/models/url_classifier.joblib"))
    parser.add_argument("--image-data", type=Path, default=Path("dataset/phishing-screenshots"))
    parser.add_argument("--image-model", type=Path, default=Path("backend/models/screenshot_classifier.keras"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--show-errors", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--skip-url", action="store_true")
    parser.add_argument("--skip-image", action="store_true")
    args = parser.parse_args()

    if not args.skip_url:
        evaluate_url_model(
            args.url_data,
            args.url_extra_data,
            args.url_model,
            args.threshold,
            args.show_errors,
        )
    if not args.skip_image:
        evaluate_image_model(
            args.image_data,
            args.image_model,
            args.threshold,
            args.show_errors,
            args.batch_size,
        )


if __name__ == "__main__":
    main()
