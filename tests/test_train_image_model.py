import argparse
import csv
import tempfile
import unittest
from pathlib import Path

from training.train_image_model import collect_samples, split_by_site


class ImageTrainingDataTests(unittest.TestCase):
    def test_metadata_dataset_uses_grouped_validation(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rows = []
            for label, class_name, groups in (
                (0, "legitimate", ("brand-a", "brand-b")),
                (1, "phishing", ("campaign-a", "campaign-b")),
            ):
                for group in groups:
                    image_path = Path(class_name) / group / "page.png"
                    absolute_path = root / image_path
                    absolute_path.parent.mkdir(parents=True, exist_ok=True)
                    absolute_path.write_bytes(b"test")
                    rows.append({"file_name": image_path.as_posix(), "label": str(label)})

            with (root / "metadata.csv").open("w", newline="", encoding="utf-8") as metadata_file:
                writer = csv.DictWriter(metadata_file, fieldnames=["file_name", "label"])
                writer.writeheader()
                writer.writerows(rows)

            parser = argparse.ArgumentParser()
            _, samples, counts = collect_samples(root, parser)
            training, validation = split_by_site(samples)

            self.assertEqual(counts, {0: 2, 1: 2})
            self.assertEqual({label for _, label in training}, {0, 1})
            self.assertEqual({label for _, label in validation}, {0, 1})
            self.assertFalse({path.parent for path, _ in training} & {path.parent for path, _ in validation})

    def test_flat_class_folders_can_be_split_by_image(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            samples = []
            for class_name, label in (("legitimate", 0), ("phishing", 1)):
                class_dir = root / class_name
                class_dir.mkdir()
                for index in range(3):
                    image_path = class_dir / f"page-{index}.png"
                    image_path.touch()
                    samples.append((image_path, label))

            training, validation = split_by_site(samples)

            self.assertEqual({label for _, label in training}, {0, 1})
            self.assertEqual({label for _, label in validation}, {0, 1})


if __name__ == "__main__":
    unittest.main()
