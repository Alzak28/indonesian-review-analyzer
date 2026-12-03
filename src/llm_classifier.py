"""Zero/few-shot LLM classifier for Indonesian e-commerce reviews (Day 5).

- Reads anonymized review text ONLY (`comment`) from `data/processed/test_reviews.csv`.
- Reads `LLM_API_KEY` (and optional `LLM_MODEL`, default `gemini-2.5-flash`) from `.env`.
- Uses a fixed prompt with labeling rules and 8 examples from TRAINING reviews only.
- Sets `temperature=0.0` and requires strict JSON output with allowed labels only.
- Retries once on invalid output, then marks the review as failed.
- Caches responses in `results/llm_cache.json` so reruns are free.
- Saves prompt, model name, and run date to `results/llm_run_metadata.json`.
- Writes predictions to `results/llm_test_predictions.csv` (compatible with `src/evaluate.py`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TEST_REVIEWS_PATH = Path("data/processed/test_reviews.csv")
TRAIN_REVIEWS_PATH = Path("data/processed/train_reviews.csv")
PREDICTIONS_PATH = Path("results/llm_test_predictions.csv")
CACHE_PATH = Path("results/llm_cache.json")
METADATA_PATH = Path("results/llm_run_metadata.json")

DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Gemini 2.5 Flash standard pay-as-you-go rates (USD per 1M tokens)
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

# 8 examples taken strictly from data/processed/train_labels.csv (never test reviews)
FEW_SHOT_TRAIN_IDS = (
    "rev_0833",
    "rev_5039",
    "rev_6643",
    "rev_0756",
    "rev_4331",
    "rev_0752",
    "rev_4726",
    "rev_1149",
)

SYSTEM_PROMPT = """You are an Indonesian e-commerce review classifier.
Classify each review's overall sentiment and mentioned topics following these exact rules:

1. Sentiment (single label, required):
- "positive": Expresses overall satisfaction, praise, or recommendation.
- "neutral": Factual, mixed/balanced without clear overall polarity, or non-committal.
- "negative": Expresses dissatisfaction, frustration, complaint, or disappointment (including sarcasm).
Tie-breaker: If a review contains a clear complaint even with a polite opener, label it "negative".

2. Topics (multi-label array of 0 or more strings):
Allowed topics ONLY:
- "product quality": Product quality, defects, broken/damaged item, wrong size/color/variant, material, fake/not as described, expired, doesn't work.
- "shipping": Delivery speed, courier, tracking, courier attitude, delivery address handling.
- "packaging": Bubble wrap, box condition, wrapping, seal, leaking due to wrapping.
- "price": Price, value for money (worth it / overpriced), budget, hidden fees.
- "service": Seller chat responsiveness/attitude, order processing/dispatch by seller, return/refund handling.
- "other": Any specific aspect that does not fit the 5 categories above (use sparingly).
If no specific topic is mentioned (e.g., general praise/neutral/complaint without naming an aspect), return [].

Indonesian slang notes: brg=barang, yg=yang, gak/ga/gk/tdk=tidak, bgt=banget, ori=original, kw=fake, cepet=cepat, lama/lemot=slow, rekomen=recommended, zonk=disappointing.

Examples (from training set):
1. Review: "Biasa saja tidak ada yang spesial"
   Output: {"sentiment": "neutral", "topics": []}
2. Review: "Wow banget deh, kirain bakal jelek ternyata bagus!"
   Output: {"sentiment": "positive", "topics": []}
3. Review: "Mantap nih kualitasnya"
   Output: {"sentiment": "positive", "topics": ["product quality"]}
4. Review: "Seller ga jujur, produk mengecewakan"
   Output: {"sentiment": "negative", "topics": ["product quality", "service"]}
5. Review: "Packaging terrible, zonk"
   Output: {"sentiment": "negative", "topics": ["packaging"]}
6. Review: "Barang rusak, pengiriman juga zonk"
   Output: {"sentiment": "negative", "topics": ["product quality", "shipping"]}
7. Review: "Tidak sesuai harga"
   Output: {"sentiment": "negative", "topics": ["price"]}
8. Review: "Packaging cukup lah"
   Output: {"sentiment": "neutral", "topics": ["packaging"]}

Return ONLY valid JSON with this exact schema:
{"sentiment": "<positive|neutral|negative>", "topics": ["<topic1>", ...]}
"""

PREDICTION_COLUMNS = [
    "review_id",
    "pred_sentiment",
    "pred_topics",
    "latency_ms",
    "is_valid",
    "failed",
    "attempts",
    "validation_error",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "model",
    "cached",
    "classified_at",
]


def load_env_file(env_path: Path = Path(".env")) -> dict[str, str]:
    """Load key=value pairs from .env without requiring external dependencies."""
    env_vars: dict[str, str] = {}
    if not env_path.exists():
        return env_vars
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            env_vars[key] = val
    return env_vars


def verify_no_test_leakage(
    train_path: Path = TRAIN_REVIEWS_PATH,
    test_path: Path = TEST_REVIEWS_PATH,
) -> None:
    """Verify zero ID/comment overlap between train and test, and that few-shot IDs are not in test."""
    if not test_path.exists():
        raise FileNotFoundError(f"Test reviews file not found: {test_path}")

    with test_path.open(encoding="utf-8", newline="") as f:
        test_rows = list(csv.DictReader(f))
    test_ids = {r["review_id"].strip() for r in test_rows}
    test_comments = {r["comment"].strip() for r in test_rows}

    leaked_ids = [rid for rid in FEW_SHOT_TRAIN_IDS if rid in test_ids]
    if leaked_ids:
        raise RuntimeError(f"Few-shot example IDs found in test set: {leaked_ids}")

    if train_path.exists():
        with train_path.open(encoding="utf-8", newline="") as f:
            train_rows = list(csv.DictReader(f))
        train_ids = {r["review_id"].strip() for r in train_rows}
        train_comments = {r["comment"].strip() for r in train_rows}
        id_overlap = train_ids & test_ids
        comment_overlap = train_comments & test_comments
        if id_overlap or comment_overlap:
            raise RuntimeError(
                f"Train/test leakage detected: {len(id_overlap)} shared IDs, "
                f"{len(comment_overlap)} shared comments."
            )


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
    max_rate_limit_retries: int = 4,
) -> tuple[str, int, int, float]:
    """Send anonymized review text ONLY to Gemini and return (raw_text, input_tokens, output_tokens, api_ms)."""
    url = f"{GEMINI_API_BASE}/{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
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
    data = json.dumps(payload).encode("utf-8")

    for rl_attempt in range(max_rate_limit_retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t_req = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            api_ms = (time.perf_counter() - t_req) * 1000.0
            break
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 429 and rl_attempt < max_rate_limit_retries:
                wait_s = 15 * (rl_attempt + 1)
                print(f"    [429 rate limit] sleeping {wait_s}s before retry...")
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
    else:
        raise RuntimeError("Exceeded rate-limit retries")

    candidates = body.get("candidates") or []
    if not candidates:
        raise ValueError(f"No candidates returned by Gemini: {body}")

    parts = candidates[0].get("content", {}).get("parts", [])
    raw_text = "".join(str(p.get("text", "")) for p in parts).strip()

    usage = body.get("usageMetadata") or {}
    in_tokens = int(usage.get("promptTokenCount") or 0)
    out_tokens = int(usage.get("candidatesTokenCount") or 0)
    return raw_text, in_tokens, out_tokens, api_ms


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost from input and output token counts."""
    return (
        (input_tokens / 1_000_000) * EST_INPUT_COST_PER_1M
        + (output_tokens / 1_000_000) * EST_OUTPUT_COST_PER_1M
    )


def prompt_hash(prompt_text: str) -> str:
    """Return short SHA-256 hex digest of the fixed prompt."""
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16]


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load cached review predictions from JSON."""
    if not cache_path.exists():
        return {}
    return json.loads(cache_path.read_text(encoding="utf-8"))


def save_cache(cache: dict[str, dict[str, Any]], cache_path: Path) -> None:
    """Persist cache dictionary atomically."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def save_metadata(model: str, p_hash: str, metadata_path: Path) -> None:
    """Save fixed prompt, model name, and run date."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": model,
        "temperature": 0.0,
        "date": datetime.now(timezone.utc).isoformat(),
        "prompt_sha256_16": p_hash,
        "few_shot_train_ids": list(FEW_SHOT_TRAIN_IDS),
        "input_cost_per_1m_usd": EST_INPUT_COST_PER_1M,
        "output_cost_per_1m_usd": EST_OUTPUT_COST_PER_1M,
        "system_prompt": SYSTEM_PROMPT,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def classify_one_with_retry(
    comment: str,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    """Classify a single review, retrying once on invalid output, then marking failed."""
    total_in = 0
    total_out = 0
    total_api_ms = 0.0
    last_error = ""
    attempts = 0

    for attempt in (1, 2):
        attempts = attempt
        try:
            raw_text, in_tok, out_tok, api_ms = call_gemini(comment=comment, api_key=api_key, model=model)
            total_in += in_tok
            total_out += out_tok
            total_api_ms += api_ms
            sentiment, topics, is_valid, err = parse_and_validate_response(raw_text)
            if is_valid:
                return {
                    "pred_sentiment": sentiment,
                    "pred_topics": json.dumps(topics),
                    "latency_ms": round(total_api_ms, 4),
                    "is_valid": True,
                    "failed": False,
                    "attempts": attempts,
                    "validation_error": "",
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "cost_usd": round(estimate_cost_usd(total_in, total_out), 8),
                    "model": model,
                    "classified_at": datetime.now(timezone.utc).isoformat(),
                }
            last_error = err
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)

    return {
        "pred_sentiment": "invalid",
        "pred_topics": "[]",
        "latency_ms": round(total_api_ms, 4),
        "is_valid": False,
        "failed": True,
        "attempts": attempts,
        "validation_error": last_error,
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cost_usd": round(estimate_cost_usd(total_in, total_out), 8),
        "model": model,
        "classified_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Day 5 LLM classifier on test reviews.")
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Number of test reviews to process (default: 10; use 0 for all).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all test reviews (same as --limit 0).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Gemini model name (overrides LLM_MODEL in .env; default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.1,
        help="Seconds to sleep between live API calls (default: 0.1).",
    )
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=PREDICTIONS_PATH,
        help="Output CSV path for predictions.",
    )
    args = parser.parse_args()

    verify_no_test_leakage()

    env_vars = load_env_file()
    api_key = os.environ.get("LLM_API_KEY") or env_vars.get("LLM_API_KEY", "")
    if not api_key or api_key == "your_api_key_here":
        raise RuntimeError("Missing valid LLM_API_KEY in environment or .env")

    model = args.model or os.environ.get("LLM_MODEL") or env_vars.get("LLM_MODEL") or DEFAULT_MODEL
    p_hash = prompt_hash(SYSTEM_PROMPT)
    save_metadata(model=model, p_hash=p_hash, metadata_path=METADATA_PATH)

    with TEST_REVIEWS_PATH.open(encoding="utf-8", newline="") as f:
        test_rows = list(csv.DictReader(f))

    limit = 0 if args.all else args.limit
    target_rows = test_rows if limit == 0 else test_rows[:limit]

    cache = load_cache(CACHE_PATH)
    results: list[dict[str, Any]] = []
    live_calls = 0
    cache_hits = 0

    for idx, row in enumerate(target_rows, start=1):
        rid = row["review_id"].strip()
        comment = row["comment"]
        cache_key = f"{model}::{p_hash}::{rid}"

        if cache_key in cache and cache[cache_key].get("is_valid"):
            entry = dict(cache[cache_key])
            entry["review_id"] = rid
            entry["cached"] = True
            cache_hits += 1
        else:
            entry = classify_one_with_retry(comment=comment, api_key=api_key, model=model)
            entry["review_id"] = rid
            if entry["is_valid"]:
                cache[cache_key] = dict(entry)
                save_cache(cache, CACHE_PATH)
            entry["cached"] = False
            live_calls += 1
            if args.sleep > 0 and idx < len(target_rows):
                time.sleep(args.sleep)

        results.append(entry)
        status = "CACHE" if entry["cached"] else ("OK" if entry["is_valid"] else "FAIL")
        print(
            f"[{idx:3d}/{len(target_rows)}] {rid} | {status:5s} | "
            f"sent={entry['pred_sentiment']:8s} | topics={entry['pred_topics']} | "
            f"{entry['latency_ms']:.1f}ms"
        )

    args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
    with args.predictions_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        for r in results:
            writer.writerow({col: r.get(col, "") for col in PREDICTION_COLUMNS})

    n_done = len(results)
    n_failed = sum(1 for r in results if r["failed"])
    avg_ms = sum(float(r["latency_ms"]) for r in results) / n_done if n_done else 0.0
    total_in = sum(int(r["input_tokens"]) for r in results)
    total_out = sum(int(r["output_tokens"]) for r in results)
    total_cost = sum(float(r["cost_usd"]) for r in results)
    est_100_cost = (total_cost / n_done) * len(test_rows) if n_done else 0.0
    est_1000_cost = (total_cost / n_done) * 1000.0 if n_done else 0.0

    print("\n=== Run Summary ===")
    print(f"Model: {model} | Prompt hash: {p_hash}")
    print(f"Processed: {n_done}/{len(test_rows)} (live API calls: {live_calls}, cache hits: {cache_hits}, failed: {n_failed})")
    print(f"Avg latency: {avg_ms:.2f} ms/review ({avg_ms / 1000.0:.4f} s/review)")
    print(f"Tokens: input={total_in}, output={total_out}")
    print(f"Batch cost: ${total_cost:.6f}")
    print(f"Estimated cost for 100 test reviews: ${est_100_cost:.6f}")
    print(f"Estimated cost per 1,000 reviews:   ${est_1000_cost:.6f}")
    print(f"Saved predictions to: {args.predictions_out}")
    print(f"Saved cache to:       {CACHE_PATH}")
    print(f"Saved metadata to:    {METADATA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
