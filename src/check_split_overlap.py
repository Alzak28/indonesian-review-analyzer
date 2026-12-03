"""Verify that train and test review splits have zero overlap.

Checks both `review_id` and normalized `comment` text between
`data/processed/train_reviews.csv` and `data/processed/test_reviews.csv`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TRAIN_REVIEWS_PATH = Path("data/processed/train_reviews.csv")
TEST_REVIEWS_PATH = Path("data/processed/test_reviews.csv")
TEST_LABELS_PATH = Path("data/processed/test_labels.csv")


def _normalize_text(text: object) -> str:
    return " ".join(str(text).strip().lower().split())


def check_split_overlap(
    train_path: Path = TRAIN_REVIEWS_PATH,
    test_path: Path = TEST_REVIEWS_PATH,
) -> dict[str, object]:
    """Return overlap statistics between train and test CSVs."""
    if not train_path.exists():
        raise FileNotFoundError(f"Train reviews file not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test reviews file not found: {test_path}")

    train_df = pd.read_csv(train_path, encoding="utf-8")
    test_df = pd.read_csv(test_path, encoding="utf-8")

    train_ids = set(train_df["review_id"].astype(str))
    test_ids = set(test_df["review_id"].astype(str))
    overlapping_ids = sorted(train_ids & test_ids)

    train_texts = {_normalize_text(t) for t in train_df["comment"]}
    test_texts = {_normalize_text(t) for t in test_df["comment"]}
    overlapping_texts = sorted(train_texts & test_texts)

    return {
        "train_count": len(train_df),
        "test_count": len(test_df),
        "overlapping_ids": overlapping_ids,
        "overlapping_texts": overlapping_texts,
        "is_clean": len(overlapping_ids) == 0 and len(overlapping_texts) == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check train/test split for overlap.")
    parser.add_argument("--train", type=Path, default=TRAIN_REVIEWS_PATH)
    parser.add_argument("--test", type=Path, default=TEST_REVIEWS_PATH)
    args = parser.parse_args()

    result = check_split_overlap(args.train, args.test)
    print(f"Train reviews: {result['train_count']}")
    print(f"Test reviews:  {result['test_count']}")
    print(f"Overlapping review_id count: {len(result['overlapping_ids'])}")
    print(f"Overlapping normalized comment count: {len(result['overlapping_texts'])}")

    if TEST_LABELS_PATH.exists():
        test_labels_df = pd.read_csv(TEST_LABELS_PATH, encoding="utf-8")
        print(f"Test labels preserved: {len(test_labels_df)} rows in {TEST_LABELS_PATH}")

    if not result["is_clean"]:
        print("ERROR: Overlap detected between train and test splits!")
        if result["overlapping_ids"]:
            print("Overlapping IDs:", result["overlapping_ids"][:10])
        if result["overlapping_texts"]:
            print("Overlapping texts:", result["overlapping_texts"][:5])
        return 1

    print("OK: Zero overlap between training and test reviews.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
