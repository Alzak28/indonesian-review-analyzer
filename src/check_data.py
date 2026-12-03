"""Day 4 data integrity, label validity, and anti-leakage verification script.

Checks:
1. Exact row counts: 100 test labels and 300 training labels.
2. Valid sentiment labels (positive, neutral, negative), valid topic lists
   (subset of the 6 PRD topics), and non-empty comments.
3. Zero exact overlap (review_id and normalized comment) and near-duplicate
   check (character n-gram cosine similarity) between train and test sets.
4. Summary of extra public sentiment rows available in cleaned_reviews.csv
   after excluding all test reviews and near-duplicates.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TRAIN_LABELS_PATH = Path("data/processed/train_labels.csv")
TEST_LABELS_PATH = Path("data/processed/test_labels.csv")
CLEANED_PATH = Path("data/processed/cleaned_reviews.csv")

VALID_SENTIMENTS = ("positive", "neutral", "negative")
VALID_TOPICS = (
    "product quality",
    "shipping",
    "packaging",
    "price",
    "service",
    "other",
)


def normalize_text(text: object) -> str:
    """Normalize whitespace and casing for duplicate comparison."""
    return " ".join(str(text).strip().lower().split())


def parse_topics(value: object) -> list[str]:
    """Parse a serialized topic list from CSV into a clean list of strings."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text or text == "[]":
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(text)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list for topics, got: {value!r}")
    return [str(item).strip() for item in parsed if str(item).strip()]


def find_near_duplicates(
    source_texts: list[str],
    target_texts: list[str],
    threshold: float = 0.85,
) -> list[tuple[int, int, float]]:
    """Return pairs (source_idx, target_idx, similarity) >= threshold."""
    if not source_texts or not target_texts:
        return []
    norm_source = [normalize_text(t) for t in source_texts]
    norm_target = [normalize_text(t) for t in target_texts]

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    all_vecs = vectorizer.fit_transform(norm_source + norm_target)
    src_vecs = all_vecs[: len(norm_source)]
    tgt_vecs = all_vecs[len(norm_source) :]

    sim_matrix = cosine_similarity(src_vecs, tgt_vecs)
    rows, cols = np.where(sim_matrix >= threshold)
    matches = [
        (int(r), int(c), float(sim_matrix[r, c]))
        for r, c in zip(rows, cols)
    ]
    matches.sort(key=lambda x: x[2], reverse=True)
    return matches


def validate_dataset(
    df: pd.DataFrame,
    name: str,
    expected_count: int | None = None,
) -> list[str]:
    """Validate required columns, row count, comments, sentiments, and topics."""
    errors: list[str] = []
    required_cols = {"review_id", "comment", "sentiment", "topics"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        errors.append(f"{name}: missing columns {sorted(missing_cols)}")
        return errors

    if expected_count is not None and len(df) != expected_count:
        errors.append(f"{name}: expected {expected_count} rows, found {len(df)}")

    if df["review_id"].isna().any() or df["review_id"].astype(str).duplicated().any():
        errors.append(f"{name}: missing or duplicate review_id values")

    empty_comments = df["comment"].isna() | (df["comment"].astype(str).str.strip() == "")
    if empty_comments.any():
        errors.append(f"{name}: {int(empty_comments.sum())} empty comments")

    invalid_sentiments = ~df["sentiment"].astype(str).str.strip().isin(VALID_SENTIMENTS)
    if invalid_sentiments.any():
        bad_vals = df.loc[invalid_sentiments, "sentiment"].unique().tolist()
        errors.append(f"{name}: invalid sentiment values {bad_vals}")

    invalid_topic_rows = 0
    for idx, raw_topics in enumerate(df["topics"]):
        try:
            topics = parse_topics(raw_topics)
            bad_topics = [t for t in topics if t not in VALID_TOPICS]
            if bad_topics:
                invalid_topic_rows += 1
                if invalid_topic_rows <= 5:
                    errors.append(f"{name} row {idx}: invalid topics {bad_topics}")
        except Exception as exc:
            invalid_topic_rows += 1
            if invalid_topic_rows <= 5:
                errors.append(f"{name} row {idx}: unparseable topics ({exc})")

    return errors


def run_checks(
    train_path: Path = TRAIN_LABELS_PATH,
    test_path: Path = TEST_LABELS_PATH,
    cleaned_path: Path = CLEANED_PATH,
    near_dup_threshold: float = 0.85,
) -> dict[str, object]:
    """Run all Day 4 data checks and return a structured summary."""
    train_df = pd.read_csv(train_path, encoding="utf-8")
    test_df = pd.read_csv(test_path, encoding="utf-8")

    errors: list[str] = []
    errors.extend(validate_dataset(train_df, "train_labels", expected_count=300))
    errors.extend(validate_dataset(test_df, "test_labels", expected_count=100))

    train_ids = set(train_df["review_id"].astype(str))
    test_ids = set(test_df["review_id"].astype(str))
    overlap_ids = sorted(train_ids & test_ids)
    if overlap_ids:
        errors.append(f"Overlapping review_id between train and test: {overlap_ids[:5]}")

    train_norm = {normalize_text(t) for t in train_df["comment"]}
    test_norm = {normalize_text(t) for t in test_df["comment"]}
    overlap_texts = sorted(train_norm & test_norm)
    if overlap_texts:
        errors.append(f"Overlapping normalized comments between train and test: {len(overlap_texts)}")

    near_dups = find_near_duplicates(
        train_df["comment"].astype(str).tolist(),
        test_df["comment"].astype(str).tolist(),
        threshold=near_dup_threshold,
    )
    if near_dups:
        errors.append(
            f"Found {len(near_dups)} near-duplicate pairs (sim >= {near_dup_threshold}) "
            "between train and test!"
        )

    extra_info: dict[str, object] = {}
    if cleaned_path.exists():
        cleaned_df = pd.read_csv(cleaned_path, encoding="utf-8")
        valid_public = cleaned_df[
            cleaned_df["sentiment"].astype(str).str.strip().isin(VALID_SENTIMENTS)
        ].copy()
        # Exclude test IDs, train IDs, and exact normalized text matches
        excluded_ids = test_ids | train_ids
        excluded_texts = test_norm | train_norm
        mask_not_id = ~valid_public["review_id"].astype(str).isin(excluded_ids)
        mask_not_text = ~valid_public["comment"].map(normalize_text).isin(excluded_texts)
        candidate_extra = valid_public[mask_not_id & mask_not_text].reset_index(drop=True)

        extra_test_near_dups = find_near_duplicates(
            candidate_extra["comment"].astype(str).tolist(),
            test_df["comment"].astype(str).tolist(),
            threshold=near_dup_threshold,
        )
        near_dup_extra_indices = {src_idx for src_idx, _, _ in extra_test_near_dups}
        extra_info = {
            "cleaned_total": len(cleaned_df),
            "candidate_extra_after_exact_exclusion": len(candidate_extra),
            "extra_near_dups_with_test": len(near_dup_extra_indices),
            "clean_extra_available": len(candidate_extra) - len(near_dup_extra_indices),
        }

    return {
        "train_count": len(train_df),
        "test_count": len(test_df),
        "train_sentiment_counts": train_df["sentiment"].value_counts().to_dict(),
        "test_sentiment_counts": test_df["sentiment"].value_counts().to_dict(),
        "overlap_ids": overlap_ids,
        "overlap_texts": overlap_texts,
        "near_dups": [
            {
                "train_id": str(train_df.iloc[s]["review_id"]),
                "test_id": str(test_df.iloc[t]["review_id"]),
                "similarity": round(sim, 4),
                "train_text": str(train_df.iloc[s]["comment"]),
                "test_text": str(test_df.iloc[t]["comment"]),
            }
            for s, t, sim in near_dups[:10]
        ],
        "extra_info": extra_info,
        "errors": errors,
        "is_valid": len(errors) == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Day 4 train/test labels and check leakage.")
    parser.add_argument("--train", type=Path, default=TRAIN_LABELS_PATH)
    parser.add_argument("--test", type=Path, default=TEST_LABELS_PATH)
    parser.add_argument("--cleaned", type=Path, default=CLEANED_PATH)
    parser.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()

    result = run_checks(args.train, args.test, args.cleaned, args.threshold)
    print("=== Data Validation Summary ===")
    print(f"Train rows: {result['train_count']}")
    print(f"Test rows:  {result['test_count']}")
    print(f"Train sentiment distribution: {result['train_sentiment_counts']}")
    print(f"Test sentiment distribution:  {result['test_sentiment_counts']}")
    print(f"Exact ID overlap:   {len(result['overlap_ids'])}")
    print(f"Exact text overlap: {len(result['overlap_texts'])}")
    print(f"Near-duplicates (sim >= {args.threshold}): {len(result['near_dups'])}")

    if result["near_dups"]:
        print("\nTop near-duplicate pairs:")
        for pair in result["near_dups"]:
            print(f"  sim={pair['similarity']}: {pair['train_id']} vs {pair['test_id']}")
            print(f"    train: {pair['train_text']}")
            print(f"    test:  {pair['test_text']}")

    if result["extra_info"]:
        info = result["extra_info"]
        print("\n=== Extra Public Sentiment Data ===")
        print(f"Total cleaned_reviews.csv: {info['cleaned_total']}")
        print(f"After exact train/test exclusion: {info['candidate_extra_after_exact_exclusion']}")
        print(f"Near-duplicates with test excluded: {info['extra_near_dups_with_test']}")
        print(f"Clean extra sentiment rows available: {info['clean_extra_available']}")

    if result["errors"]:
        print("\nERRORS FOUND:")
        for err in result["errors"]:
            print(f"  - {err}")
        return 1

    print("\nOK: All data checks passed with zero leakage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
