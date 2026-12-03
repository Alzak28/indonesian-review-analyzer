"""Repeatable Day 2 data cleaning, anonymization, and train/test sampling script.

Reads raw reviews from data/raw/raw_reviews.csv (never modifying raw data),
cleans text while preserving Indonesian slang, negations, and emojis,
anonymizes PII (names, phone numbers, addresses, emails, usernames),
and samples 100 test + 300 train reviews with a fixed seed and zero overlap.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/raw_reviews.csv")
PROCESSED_DIR = Path("data/processed")
CLEANED_PATH = PROCESSED_DIR / "cleaned_reviews.csv"
TEST_PATH = PROCESSED_DIR / "test_reviews.csv"
TRAIN_PATH = PROCESSED_DIR / "train_reviews.csv"

SEED = 42
TEST_SIZE = 100
TRAIN_SIZE = 300

# Common non-name role words that may follow salutations in marketplace reviews
NON_NAME_ROLES = {
    "admin",
    "seller",
    "penjual",
    "kurir",
    "driver",
    "ojol",
    "min",
    "cs",
    "toko",
    "shop",
    "store",
    "abang",
    "paket",
    "nya",
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
USERNAME_RE = re.compile(r"(?<![A-Za-z0-9._%+-])@[A-Za-z0-9_.]{2,}")
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+62|62|0)[\s\-]?8[1-9][0-9\s\-]{5,11}[0-9](?!\d)"
    r"|(?<!\d)(?:\+62|62|0)[2-9][0-9]{1,2}[\s\-]?[0-9]{5,8}(?!\d)"
)
ADDRESS_RE = re.compile(
    r"(?i)"
    r"(?:\b(?:jl\.?|jalan)\s+[A-Za-z0-9.\s,\-/]{3,50}"
    r"|\b(?:rt|rw)\.?\s*\d{1,3}(?:\s*/\s*(?:rt|rw)?\.?\s*\d{1,3})?"
    r"|\b(?:kec\.?|kecamatan|kab\.?|kabupaten|kel\.?|kelurahan)\s+[A-Za-z.\s]{3,30}"
    r"|\bblok\s+[A-Za-z0-9\-/]{1,10}(?:\s+no\.?\s*\d+[A-Za-z]?)?)"
)
LABELED_NAME_RE = re.compile(
    r"(?i)\b(?:nama|penerima|pengirim|atas\s+nama|a\.?n\.?)\s*[:\-]\s*([A-Za-z][A-Za-z.']*(?:\s+[A-Za-z][A-Za-z.']*){0,2})"
)
SALUTATION_NAME_RE = re.compile(
    r"\b(?:kak|mas|mbak|mba|pak|bpk|bu|ibu|bang|om|tante|sis|bro)\s+([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)"
)
REPEATED_LETTER_RE = re.compile(r"([A-Za-z])\1{2,}")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class AnonymizationStats:
    """Tracks masked PII counts and before/after examples."""

    counts: dict[str, int] = field(
        default_factory=lambda: {
            "email": 0,
            "username": 0,
            "phone": 0,
            "address": 0,
            "name": 0,
        }
    )
    examples: list[tuple[str, str, str]] = field(default_factory=list)

    def record(self, category: str, n: int, before: str, after: str) -> None:
        if n <= 0:
            return
        self.counts[category] += n
        if len(self.examples) < 20 and before != after:
            self.examples.append((category, before, after))

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def clean_text(text: str) -> str:
    """Normalize whitespace and excessive repeated letters while keeping slang, negations, and emojis."""
    text = WHITESPACE_RE.sub(" ", str(text)).strip()
    text = REPEATED_LETTER_RE.sub(r"\1\1", text)
    return text


def anonymize_text(text: str, stats: AnonymizationStats | None = None) -> str:
    """Mask emails, usernames, phone numbers, addresses, and names in text."""
    original = text

    def _sub(pattern: re.Pattern[str], repl: str, category: str, current: str) -> str:
        updated, n = pattern.subn(repl, current)
        if stats is not None and n > 0:
            stats.record(category, n, original, updated)
        return updated

    text = _sub(EMAIL_RE, "[EMAIL]", "email", text)
    text = _sub(USERNAME_RE, "[USERNAME]", "username", text)
    text = _sub(PHONE_RE, "[PHONE]", "phone", text)
    text = _sub(ADDRESS_RE, "[ADDRESS]", "address", text)

    # Labeled names (e.g., "Nama: Budi Santoso")
    def _replace_labeled_name(match: re.Match[str]) -> str:
        prefix = match.group(0)[: match.start(1) - match.start(0)]
        return f"{prefix}[NAME]"

    updated, n_labeled = LABELED_NAME_RE.subn(_replace_labeled_name, text)
    if stats is not None and n_labeled > 0:
        stats.record("name", n_labeled, original, updated)
    text = updated

    # Salutation + capitalized name (e.g., "Kak Rina"), skipping marketplace roles
    n_sal = 0

    def _replace_sal_name(match: re.Match[str]) -> str:
        nonlocal n_sal
        candidate = match.group(1)
        if candidate.lower().split()[0] in NON_NAME_ROLES:
            return match.group(0)
        n_sal += 1
        prefix = match.group(0)[: match.start(1) - match.start(0)]
        return f"{prefix}[NAME]"

    updated = SALUTATION_NAME_RE.sub(_replace_sal_name, text)
    if stats is not None and n_sal > 0:
        stats.record("name", n_sal, original, updated)
    text = updated

    return text


def run_pipeline(
    raw_path: Path = RAW_PATH,
    processed_dir: Path = PROCESSED_DIR,
    seed: int = SEED,
    test_size: int = TEST_SIZE,
    train_size: int = TRAIN_SIZE,
) -> dict[str, object]:
    """Execute cleaning, anonymization, deduplication, and deterministic splitting."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Place raw_reviews.csv there first."
        )

    df_raw = pd.read_csv(raw_path, encoding="utf-8")
    raw_count = len(df_raw)

    df = df_raw.copy()
    df = df.dropna(subset=["comment"])
    df["comment"] = df["comment"].astype(str).map(clean_text)
    df = df[df["comment"].str.len() > 0].copy()
    after_empty_count = len(df)

    stats = AnonymizationStats()
    df["comment"] = df["comment"].map(lambda t: anonymize_text(t, stats))

    df = df.drop_duplicates(subset=["comment"], keep="first").reset_index(drop=True)
    dedup_count = len(df)

    df.insert(0, "review_id", [f"rev_{i:04d}" for i in range(len(df))])

    needed = test_size + train_size
    if len(df) < needed:
        raise ValueError(f"Need {needed} unique cleaned reviews, but only found {len(df)}.")

    sampled = df.sample(n=needed, random_state=seed).reset_index(drop=True)
    test_df = sampled.iloc[:test_size][["review_id", "comment"]].copy()
    train_df = sampled.iloc[test_size:][["review_id", "comment", "rating", "category"]].copy()

    # Anti-leakage checks
    assert set(test_df["review_id"]).isdisjoint(set(train_df["review_id"])), "ID overlap!"
    assert set(test_df["comment"]).isdisjoint(set(train_df["comment"])), "Comment overlap!"

    processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_dir / "cleaned_reviews.csv", index=False, encoding="utf-8")
    test_df.to_csv(processed_dir / "test_reviews.csv", index=False, encoding="utf-8")
    train_df.to_csv(processed_dir / "train_reviews.csv", index=False, encoding="utf-8")

    return {
        "raw_count": raw_count,
        "after_empty_count": after_empty_count,
        "dedup_count": dedup_count,
        "test_count": len(test_df),
        "train_count": len(train_df),
        "stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean, anonymize, and split reviews.")
    parser.add_argument("--raw-path", type=Path, default=RAW_PATH)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    summary = run_pipeline(
        raw_path=args.raw_path,
        processed_dir=args.processed_dir,
        seed=args.seed,
    )
    stats: AnonymizationStats = summary["stats"]  # type: ignore[assignment]

    print("=== Cleaning Summary ===")
    print(f"Raw rows:              {summary['raw_count']}")
    print(f"After empty removal:   {summary['after_empty_count']}")
    print(f"Unique cleaned rows:   {summary['dedup_count']}")
    print(f"Test sample rows:      {summary['test_count']} -> {args.processed_dir / 'test_reviews.csv'}")
    print(f"Train sample rows:     {summary['train_count']} -> {args.processed_dir / 'train_reviews.csv'}")
    print()
    print("=== Anonymization Summary ===")
    print(f"Total items masked:    {stats.total}")
    for cat, cnt in stats.counts.items():
        print(f"  - {cat:10s}: {cnt}")

    if stats.examples:
        print("\n=== Masked Examples (up to 20) ===")
        for idx, (cat, before, after) in enumerate(stats.examples, start=1):
            print(f"[{idx}] ({cat})")
            print(f"  Before: {before}")
            print(f"  After:  {after}")
    else:
        print("\nNo PII patterns matched in the dataset.")


if __name__ == "__main__":
    main()
