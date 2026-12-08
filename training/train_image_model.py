import argparse
import csv
from pathlib import Path

import numpy as np

IMAGE_SIZE = (224, 224)
CLASS_NAMES = ["legitimate", "phishing"]
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}


def collect_samples(data_dir: Path, parser):
    root = data_dir.resolve()
    metadata_path = root / "metadata.csv"
    samples = []

    if metadata_path.is_file():
        with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
            for row in csv.DictReader(metadata_file):
                try:
                    label = int(row["label"])
                    image_path = (root / row["file_name"]).resolve()
                except (KeyError, TypeError, ValueError):
                    parser.error("Dataset metadata.csv must contain file_name and integer label columns.")
                if label not in (0, 1) or not image_path.is_relative_to(root):
                    parser.error(f"Invalid dataset entry: {row}")
                if not image_path.is_file():
                    parser.error(f"Image referenced by metadata is missing: {image_path}")
                samples.append((image_path, label))
    else:
        for label, class_name in enumerate(CLASS_NAMES):
            class_dir = root / class_name
            if not class_dir.is_dir():
                parser.error(f"Expected images in {class_dir}")
            samples.extend(
                (path, label)
                for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )

    counts = {label: sum(sample_label == label for _, sample_label in samples) for label in (0, 1)}
    if not samples or not all(counts.values()):
        parser.error("The dataset must contain images for both legitimate (0) and phishing (1).")
    return root, samples, counts


def split_by_site(samples, seed=42, validation_fraction=0.2):
    random = np.random.default_rng(seed)
    train_samples = []
    validation_samples = []
    for label in (0, 1):
        groups = {}
        for path, sample_label in samples:
            if sample_label == label:
                group = path if path.parent.name in CLASS_NAMES else path.parent
                groups.setdefault(group, []).append(path)
        group_names = list(groups)
        if len(group_names) < 2:
            raise ValueError(f"Need at least two distinct site folders for class label {label}.")
        random.shuffle(group_names)
        validation_group_count = max(1, round(len(group_names) * validation_fraction))
        validation_group_count = min(validation_group_count, len(group_names) - 1)
        validation_groups = set(group_names[:validation_group_count])
        for group, paths in groups.items():
            target = validation_samples if group in validation_groups else train_samples
            target.extend((path, label) for path in paths)
    random.shuffle(train_samples)
    random.shuffle(validation_samples)
    return train_samples, validation_samples


def make_dataset(tf, samples, batch_size, shuffle):
    paths = [str(path) for path, _ in samples]
    labels = np.asarray([label for _, label in samples], dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path, label):
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize_with_pad(image, IMAGE_SIZE[0], IMAGE_SIZE[1])
        return image, label

    if shuffle:
        dataset = dataset.shuffle(len(samples), seed=42, reshuffle_each_iteration=True)
    return dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _compile_model(keras, learning_rate: float, model):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )


def main():
    parser = argparse.ArgumentParser(description="Train the PhishGuard screenshot classifier.")
    parser.add_argument("--data", type=Path, required=True, help="Folder containing legitimate/ and phishing/ images")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("backend/models/screenshot_classifier.keras"),
        help="Output Keras model path",
    )
    parser.add_argument("--epochs", type=int, default=6, help="Stage-1 head warmup epochs")
    parser.add_argument("--fine-tune-epochs", type=int, default=8, help="Stage-2 backbone fine-tuning epochs")
    parser.add_argument("--unfreeze-layers", type=int, default=30, help="Top backbone layers to fine-tune")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.epochs < 1 or args.fine_tune_epochs < 0 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive integers; --fine-tune-epochs must be >= 0.")
    _, samples, total_counts = collect_samples(args.data, parser)
    try:
        training_samples, validation_samples = split_by_site(samples)
    except ValueError as exc:
        parser.error(str(exc))

    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError:
        parser.error("TensorFlow is required for training; install the project requirements first.")

    training = make_dataset(tf, training_samples, args.batch_size, shuffle=True)
    validation = make_dataset(tf, validation_samples, args.batch_size, shuffle=False)
    training_counts = {
        label: sum(sample_label == label for _, sample_label in training_samples)
        for label in (0, 1)
    }
    class_weight = {
        label: len(training_samples) / (2 * count)
        for label, count in training_counts.items()
    }
    print(
        "Dataset counts — "
        f"legitimate: {total_counts[0]}, phishing: {total_counts[1]}; "
        f"training: {len(training_samples)}, validation: {len(validation_samples)}"
    )

    backbone = keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = False

    augmentation = keras.Sequential(
        [
            keras.layers.RandomBrightness(0.12),
            keras.layers.RandomContrast(0.12),
            keras.layers.RandomZoom(height_factor=(-0.06, 0.06), width_factor=(-0.06, 0.06)),
        ],
        name="screenshot_augmentation",
    )

    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    x = augmentation(inputs)
    features = backbone(x, training=False)
    features = keras.layers.GlobalAveragePooling2D()(features)
    features = keras.layers.Dropout(0.3)(features)
    features = keras.layers.Dense(128, activation="relu")(features)
    features = keras.layers.Dropout(0.2)(features)
    outputs = keras.layers.Dense(1, activation="sigmoid")(features)
    model = keras.Model(inputs, outputs)

    _compile_model(keras, 1e-3, model)
    print("Stage 1: training classification head...")
    history = model.fit(
        training,
        validation_data=validation,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_pr_auc",
                mode="max",
                patience=2,
                restore_best_weights=True,
            )
        ],
    )

    best_metrics = {
        "val_pr_auc": float(np.max(history.history["val_pr_auc"])),
        "val_precision": float(history.history["val_precision"][int(np.argmax(history.history["val_pr_auc"]))]),
        "val_recall": float(history.history["val_recall"][int(np.argmax(history.history["val_pr_auc"]))]),
        "val_auc": float(history.history["val_auc"][int(np.argmax(history.history["val_pr_auc"]))]),
    }
    stage1_weights = model.get_weights()

    if args.fine_tune_epochs > 0 and args.unfreeze_layers > 0:
        backbone.trainable = True
        cutoff = max(0, len(backbone.layers) - args.unfreeze_layers)
        for layer in backbone.layers[:cutoff]:
            layer.trainable = False
        for layer in backbone.layers[cutoff:]:
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False

        _compile_model(keras, 5e-5, model)
        print(f"Stage 2: fine-tuning top {args.unfreeze_layers} EfficientNetB0 layers...")
        ft_history = model.fit(
            training,
            validation_data=validation,
            epochs=args.fine_tune_epochs,
            class_weight=class_weight,
            callbacks=[
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_pr_auc",
                    mode="max",
                    factor=0.5,
                    patience=2,
                    min_lr=1e-6,
                ),
                keras.callbacks.EarlyStopping(
                    monitor="val_pr_auc",
                    mode="max",
                    patience=3,
                    restore_best_weights=True,
                ),
            ],
        )
        best_ft_epoch = int(np.argmax(ft_history.history["val_pr_auc"]))
        if ft_history.history["val_pr_auc"][best_ft_epoch] >= best_metrics["val_pr_auc"]:
            best_metrics = {
                "val_pr_auc": float(ft_history.history["val_pr_auc"][best_ft_epoch]),
                "val_precision": float(ft_history.history["val_precision"][best_ft_epoch]),
                "val_recall": float(ft_history.history["val_recall"][best_ft_epoch]),
                "val_auc": float(ft_history.history["val_auc"][best_ft_epoch]),
            }
        else:
            model.set_weights(stage1_weights)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(
        f"Best validation PR-AUC: {best_metrics['val_pr_auc']:.4f}; "
        f"ROC-AUC: {best_metrics['val_auc']:.4f}; "
        f"precision: {best_metrics['val_precision']:.4f}; "
        f"recall: {best_metrics['val_recall']:.4f}"
    )
    print(f"Saved screenshot classifier to {args.output}")


if __name__ == "__main__":
    main()
