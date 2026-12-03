"""Suggest sentiment and complaint topics for the 300 training reviews using Google Gemini.

- Reads only `data/processed/train_reviews.csv` and sends only anonymized `comment` text.
- Reads `LLM_API_KEY` (and optional `LLM_MODEL`) from `.env`.
- Validates output strictly against `docs/labeling_rules.md` and flags invalid output.
- Saves progress incrementally to `data/processed/train_suggestions.csv` so reruns resume.
- Defaults to `--limit 10` so you can inspect results and estimated cost before running all 300.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from check_split_overlap import check_split_overlap

TRAIN_REVIEWS_PATH = Path("data/processed/train_reviews.csv")
SUGGESTIONS_PATH = Path("data/processed/train_suggestions.csv")

DEFAULT_MODEL = "gemini-2.5-flash"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Estimated Gemini 2.5 Flash standard pay-as-you-go rates (USD per 1M tokens)
EST_INPUT_COST_PER_1M = 0.15
EST_OUTPUT_COST_PER_1M = 0.60

VALID_SENTIMENTS = ("positive", "neutral", "negative")
VALID_TOPICS = (
    "product quality",
    "shipping",
    "packaging",
    "price",
    "service",
    "other",
)

SYSTEM_PROMPT = """You are an Indonesian e-commerce review labeler.
Follow these exact labeling rules:

1. Sentiment (single label, required):
- "positive": Expresses overall satisfaction, praise, or recommendation.
- "neutral": Factual, mixed/balanced without clear overall polarity, or non-committal.
- "negative": Expresses dissatisfaction, frustration, complaint, or disappointment (including sarcasm).
Tie-breaker: If a review contains a clear complaint even with a polite opener, label it "negative".

2. Complaint Topics (multi-label array of 0 or more strings):
Tag a topic ONLY when the review expresses a complaint or issue about that aspect.
If the review is purely positive and has no complaint, return [].
Allowed topics ONLY:
- "product quality": Defects, broken/damaged item, wrong size/color/variant, poor material, fake/not as described, expired, doesn't work.
- "shipping": Late delivery, slow courier, lost/stuck tracking, courier attitude, wrong delivery address handling by courier.
- "packaging": Thin/no bubble wrap, torn/wet/dented box, leaking due to poor wrapping, missing seal.
- "price": Too expensive, not worth the price (overpriced), hidden fees, mismatch between price and quality/quantity.
- "service": Unresponsive/rude seller chat, slow order processing/dispatch by seller, refused return/refund, misleading seller promises.
- "other": Any complaint that does not fit the 5 categories above (use sparingly).

Indonesian slang notes: brg=barang, yg=yang, gak/ga/gk/tdk=tidak, bgt=banget, ori=original, kw=fake, cepet=cepat, lama/lemot=slow, rekomen=recommended, zonk=disappointing.

Return ONLY valid JSON with this exact schema:
{"sentiment": "<positive|neutral|negative>", "topics": ["<topic1>", ...]}
"""

SUGGESTION_COLUMNS = [
    "review_id",
    "comment",
    "suggested_sentiment",
    "suggested_topics",
    "is_valid",
    "validation_error",
    "raw_output",
    "model",
    "input_tokens",
    "output_tokens",
    "suggested_at",
]


def parse_and_validate_response(raw_text: str) -> tuple[str, list[str], bool, str]:
    """Validate LLM JSON output against allowed sentiment and topic labels."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return "", [], False, f"Invalid JSON: {exc}"

    if not isinstance(data, dict):
        return "", [], False, "Response JSON is not an object"

    errors: list[str] = []
    sentiment = data.get("sentiment")
    if not isinstance(sentiment, str) or sentiment not in VALID_SENTIMENTS:
        errors.append(f"Invalid sentiment: {sentiment!r}")
        sentiment_out = ""
    else:
        sentiment_out = sentiment

    raw_topics = data.get("topics")
    topics_out: list[str] = []
    if not isinstance(raw_topics, list):
        errors.append(f"Topics must be a list, got {type(raw_topics).__name__}")
    else:
        seen: set[str] = set()
        for item in raw_topics:
            if not isinstance(item, str) or item not in VALID_TOPICS:
                errors.append(f"Invalid topic: {item!r}")
            elif item not in seen:
                seen.add(item)
                topics_out.append(item)

    if errors:
        return sentiment_out, topics_out, False, "; ".join(errors)
    return sentiment_out, topics_out, True, ""


def call_gemini(
    comment: str,
    api_key: str,
    model: str,
    timeout: int = 30,
) -> tuple[str, int, int]:
    """Send anonymized review text to Gemini and return (raw_text, input_tokens, output_tokens)."""
    url = f"{GEMINI_API_BASE}/{model}:generateContent"
    payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [
            {
                "role": "user",
                "parts": [{"text": f"Review text:\n{comment}"}],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(
        url,
        params={"key": api_key},
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    body = resp.json()

    candidates = body.get("candidates") or []
    if not candidates:
        raise ValueError(f"No candidates returned by Gemini: {body}")

    parts = candidates[0].get("content", {}).get("parts", [])
    raw_text = "".join(str(p.get("text", "")) for p in parts).strip()

    usage = body.get("usageMetadata") or {}
    in_tokens = int(usage.get("promptTokenCount") or 0)
    out_tokens = int(usage.get("candidatesTokenCount") or 0)
    return raw_text, in_tokens, out_tokens


def load_existing_suggestions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, encoding="utf-8")
    existing: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        rid = str(row["review_id"])
        existing[rid] = {col: row.get(col, "") for col in SUGGESTION_COLUMNS}
    return existing


def save_suggestions(
    train_df: pd.DataFrame,
    suggestions: dict[str, dict[str, Any]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in train_df.iterrows():
        rid = str(row["review_id"])
        if rid in suggestions:
            rows.append(suggestions[rid])
    out_df = pd.DataFrame(rows, columns=SUGGESTION_COLUMNS)
    out_df.to_csv(path, index=False, encoding="utf-8")


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (
        (input_tokens / 1_000_000) * EST_INPUT_COST_PER_1M
        + (output_tokens / 1_000_000) * EST_OUTPUT_COST_PER_1M
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Suggest sentiment and topics for training reviews using Gemini."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max number of un-suggested reviews to process in this run (default: 10). Use 0 for all remaining.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all remaining training reviews (same as --limit 0).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Gemini model name (overrides LLM_MODEL in .env; default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--retry-invalid",
        action="store_true",
        help="Re-run reviews previously flagged with is_valid=False.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Seconds to pause between API calls (default: 0.2).",
    )
    args = parser.parse_args()

    overlap = check_split_overlap()
    if not overlap["is_clean"]:
        print("ERROR: Train/test overlap detected. Aborting before calling LLM.")
        return 1

    load_dotenv()
    api_key = (os.getenv("LLM_API_KEY") or "").strip()
    if not api_key or api_key == "your_api_key_here":
        print("ERROR: LLM_API_KEY is missing or still set to 'your_api_key_here' in .env.")
        return 1

    model = (args.model or os.getenv("LLM_MODEL") or DEFAULT_MODEL).strip()
    limit = 0 if args.all else max(0, args.limit)

    train_df = pd.read_csv(TRAIN_REVIEWS_PATH, encoding="utf-8")
    existing = load_existing_suggestions(SUGGESTIONS_PATH)

    pending_rows = []
    for _, row in train_df.iterrows():
        rid = str(row["review_id"])
        prev = existing.get(rid)
        if prev is None:
            pending_rows.append(row)
        elif args.retry_invalid and not bool(prev.get("is_valid", False)):
            pending_rows.append(row)

    if limit > 0:
        to_process = pending_rows[:limit]
    else:
        to_process = pending_rows

    print(f"Model: {model}")
    print(f"Total training reviews: {len(train_df)}")
    print(f"Already saved in {SUGGESTIONS_PATH}: {len(existing)}")
    print(f"To process this run: {len(to_process)}")

    if not to_process:
        print("Nothing to process. All requested training reviews already have suggestions.")
        return 0

    run_in_tokens = 0
    run_out_tokens = 0
    valid_count = 0
    invalid_count = 0

    for i, row in enumerate(to_process, start=1):
        rid = str(row["review_id"])
        # Send ONLY anonymized comment text (never rating, category, or test data)
        comment = str(row["comment"])

        try:
            raw_text, in_tok, out_tok = call_gemini(comment=comment, api_key=api_key, model=model)
            sentiment, topics, is_valid, val_err = parse_and_validate_response(raw_text)
        except Exception as exc:  # noqa: BLE001
            raw_text = ""
            in_tok = 0
            out_tok = 0
            sentiment = ""
            topics = []
            is_valid = False
            val_err = f"API/Request error: {exc}"

        run_in_tokens += in_tok
        run_out_tokens += out_tok
        if is_valid:
            valid_count += 1
        else:
            invalid_count += 1

        existing[rid] = {
            "review_id": rid,
            "comment": comment,
            "suggested_sentiment": sentiment,
            "suggested_topics": json.dumps(topics, ensure_ascii=False),
            "is_valid": is_valid,
            "validation_error": val_err,
            "raw_output": raw_text,
            "model": model,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "suggested_at": datetime.now(timezone.utc).isoformat(),
        }
        # Save after each review so reruns never repeat completed work
        save_suggestions(train_df, existing, SUGGESTIONS_PATH)

        status = "VALID" if is_valid else f"INVALID ({val_err})"
        print(f"[{i}/{len(to_process)}] {rid} -> sentiment={sentiment!r}, topics={topics} [{status}]")

        if i < len(to_process) and args.sleep > 0:
            time.sleep(args.sleep)

    run_cost = estimate_cost_usd(run_in_tokens, run_out_tokens)
    avg_in = run_in_tokens / len(to_process)
    avg_out = run_out_tokens / len(to_process)
    est_300_cost = estimate_cost_usd(int(avg_in * len(train_df)), int(avg_out * len(train_df)))

    print("\n--- Run Summary ---")
    print(f"Processed: {len(to_process)} | Valid: {valid_count} | Invalid/Flagged: {invalid_count}")
    print(f"Tokens used this run: input={run_in_tokens:,}, output={run_out_tokens:,}")
    print(
        f"Estimated cost this run: ${run_cost:.6f} "
        f"(assuming ${EST_INPUT_COST_PER_1M}/1M input, ${EST_OUTPUT_COST_PER_1M}/1M output)"
    )
    print(f"Estimated total cost for all {len(train_df)} reviews: ${est_300_cost:.6f}")
    print(f"Saved progress to: {SUGGESTIONS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
