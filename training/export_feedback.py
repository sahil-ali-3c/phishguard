import argparse
import csv
from pathlib import Path

from backend.app.database import SessionLocal
from backend.app.models import Scan, ScanFeedback, ScanTypeEnum


def export_url_feedback(output_path: Path) -> int:
    db = SessionLocal()
    try:
        rows = (
            db.query(Scan.input_value, ScanFeedback.corrected_label)
            .join(ScanFeedback, ScanFeedback.scan_id == Scan.id)
            .filter(Scan.scan_type == ScanTypeEnum.URL)
            .all()
        )
    finally:
        db.close()

    deduped: dict[str, str] = {}
    for url, label in rows:
        clean_url = (url or "").strip()
        clean_label = (label or "").strip().lower()
        if clean_url and clean_label in ("legitimate", "phishing"):
            deduped[clean_url] = clean_label

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["url", "label"])
        for url, label in deduped.items():
            writer.writerow([url, label])

    print(f"Exported {len(deduped)} feedback-labeled URLs to {output_path}")
    return len(deduped)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export user-verified URL scan feedback for retraining.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/url-dataset/feedback_urls.csv"),
        help="Destination CSV path",
    )
    args = parser.parse_args()
    export_url_feedback(args.output)


if __name__ == "__main__":
    main()
