import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DATASET_REPO = "shresthsamyak/phishing-website-screenshots"
DATASET_REVISION = "757b719a5f348e393103ec0eee9f41f5bd26c0ad"


def main():
    parser = argparse.ArgumentParser(description="Download the PhishGuard screenshot training dataset.")
    parser.add_argument("--output", type=Path, default=Path("dataset/phishing-screenshots"))
    args = parser.parse_args()

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Downloading {DATASET_REPO} ({DATASET_REVISION}) to {output_dir}. "
        "The dataset is approximately 5.8 GB."
    )
    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        local_dir=str(output_dir),
        allow_patterns=[
            "README.md",
            "metadata.csv",
            "legitimate/**/*.png",
            "phishing/**/*.png",
        ],
    )
    print(f"Dataset downloaded to {output_dir}")


if __name__ == "__main__":
    main()
