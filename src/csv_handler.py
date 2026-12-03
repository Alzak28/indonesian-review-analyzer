"""CSV validation, anonymization, and session-cached batch processing for Day 6."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import pandas as pd

from src.clean_and_split import anonymize_text, clean_text
from src.predictor import MAX_REVIEW_CHARS, PredictionError, predict

MAX_CSV_ROWS = 500
PREFERRED_TEXT_COLUMNS = (
    "comment",
    "review",
    "review_text",
    "text",
    "ulasan",
    "komentar",
)


@dataclass(frozen=True)
class PreparedRow:
    """Single validated and anonymized row ready for prediction."""

    row_number: int
    anonymized_text: str


@dataclass
class PreparedCSV:
    """Result of validating and anonymizing an uploaded CSV dataframe."""

    valid_rows: list[PreparedRow] = field(default_factory=list)
    bad_rows: list[dict[str, Any]] = field(default_factory=list)
    total_input_rows: int = 0
    truncated_count: int = 0


@dataclass
class BatchResult:
    """Result of batch-predicting prepared CSV rows with caching."""

    records: list[dict[str, Any]] = field(default_factory=list)
    failed_rows: list[dict[str, Any]] = field(default_factory=list)
    cache_hits: int = 0
    api_calls: int = 0
    fatal_error: str = ""
    limit_reached: bool = False


def read_uploaded_csv(file_obj: Any) -> pd.DataFrame:
    """Read an uploaded CSV file-like object or bytes into a string DataFrame."""
    if hasattr(file_obj, "getvalue"):
        raw_bytes = file_obj.getvalue()
    elif hasattr(file_obj, "read"):
        raw_bytes = file_obj.read()
    elif isinstance(file_obj, (bytes, bytearray)):
        raw_bytes = bytes(file_obj)
    else:
        raise ValueError("Unsupported CSV input.")

    if not raw_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(
                io.BytesIO(raw_bytes),
                dtype=str,
                keep_default_na=False,
                encoding=encoding,
            )
            if df.empty and len(df.columns) == 0:
                raise ValueError("Uploaded CSV has no columns or rows.")
            return df
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_exc = exc

    raise ValueError(f"Could not parse CSV file: {last_exc}")


def detect_review_column(columns: Sequence[str]) -> str | None:
    """Return the best matching review text column name, or None if not obvious."""
    lower_map = {str(col).strip().lower(): str(col) for col in columns}
    for candidate in PREFERRED_TEXT_COLUMNS:
        if candidate in lower_map:
            return lower_map[candidate]
    return None


def prepare_csv_rows(
    df: pd.DataFrame,
    text_column: str,
    max_rows: int = MAX_CSV_ROWS,
) -> PreparedCSV:
    """Validate column presence, cap at max_rows, report bad/empty rows, and anonymize text."""
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' was not found in the CSV.")

    total_rows = len(df)
    truncated_count = max(0, total_rows - max_rows)
    sliced = df.iloc[:max_rows]

    result = PreparedCSV(
        total_input_rows=total_rows,
        truncated_count=truncated_count,
    )

    for idx, raw_val in enumerate(sliced[text_column].tolist(), start=1):
        raw_str = "" if raw_val is None else str(raw_val)
        cleaned = clean_text(raw_str)
        if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
            result.bad_rows.append({"row_number": idx, "reason": "Empty review text"})
            continue
        if len(cleaned) > MAX_REVIEW_CHARS:
            result.bad_rows.append(
                {
                    "row_number": idx,
                    "reason": f"Too long ({len(cleaned)} chars > {MAX_REVIEW_CHARS})",
                }
            )
            continue

        anonymized = anonymize_text(cleaned)
        if not anonymized.strip():
            result.bad_rows.append(
                {"row_number": idx, "reason": "Empty after anonymization"}
            )
            continue

        result.valid_rows.append(
            PreparedRow(row_number=idx, anonymized_text=anonymized)
        )

    return result


def process_reviews_batch(
    prepared_rows: Sequence[PreparedRow],
    cache: dict[str, dict[str, Any]],
    predict_fn: Callable[[str], dict[str, Any]] = predict,
    progress_callback: Callable[[int, int], None] | None = None,
    max_api_calls: int | None = None,
) -> BatchResult:
    """Classify prepared rows using an in-memory session cache so duplicates are skipped."""
    batch = BatchResult()
    total = len(prepared_rows)

    for idx, row in enumerate(prepared_rows, start=1):
        cache_key = row.anonymized_text
        if cache_key in cache:
            pred = cache[cache_key]
            batch.cache_hits += 1
            was_cached = True
        else:
            if max_api_calls is not None and batch.api_calls >= max_api_calls:
                batch.limit_reached = True
                if progress_callback is not None:
                    progress_callback(total, total)
                break
            try:
                pred = predict_fn(row.anonymized_text)
                cache[cache_key] = pred
                batch.api_calls += 1
                was_cached = False
            except PredictionError as exc:
                msg = str(exc)
                batch.failed_rows.append({"row_number": row.row_number, "reason": msg})
                if "Missing LLM API key" in msg or "Authentication failed" in msg:
                    batch.fatal_error = msg
                    if progress_callback is not None:
                        progress_callback(idx, total)
                    break
                if progress_callback is not None:
                    progress_callback(idx, total)
                continue
            except ValueError as exc:
                batch.failed_rows.append({"row_number": row.row_number, "reason": str(exc)})
                if progress_callback is not None:
                    progress_callback(idx, total)
                continue

        batch.records.append(
            {
                "row_number": row.row_number,
                "review_text": row.anonymized_text,
                "sentiment": pred["sentiment"],
                "topics": list(pred["topics"]),
                "confidence": pred["confidence"],
                "cached": was_cached,
            }
        )
        if progress_callback is not None:
            progress_callback(idx, total)

    return batch
