"""Model configuration and single-predict inference module for Day 6 Streamlit app.

Uses the Day 5 winning LLM (few-shot Gemini) with strict label validation,
PII anonymization before any API call, and safe secret loading.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.clean_and_split import anonymize_text, clean_text
from src.llm_classifier import (
    DEFAULT_MODEL,
    GEMINI_API_BASE,
    SYSTEM_PROMPT,
    VALID_SENTIMENTS,
    VALID_TOPICS,
    load_env_file,
    parse_and_validate_response,
)

MAX_REVIEW_CHARS = 2000
DEFAULT_TIMEOUT_SECONDS = 25
DEFAULT_CONFIDENCE_FALLBACK = 0.85

APP_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    'Return ONLY valid JSON with this exact schema:\n'
    '{"sentiment": "<positive|neutral|negative>", "topics": ["<topic1>", ...]}',
    '3. Confidence (float between 0.0 and 1.0, required):\n'
    '- Estimate your confidence in the sentiment and topic labels (0.0 = very uncertain, 1.0 = very certain).\n\n'
    'Return ONLY valid JSON with this exact schema:\n'
    '{"sentiment": "<positive|neutral|negative>", "topics": ["<topic1>", ...], "confidence": 0.90}',
)


class PredictionError(RuntimeError):
    """User-safe error raised when LLM prediction fails."""


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the LLM predictor (never log or display api_key)."""

    api_key: str
    model: str = DEFAULT_MODEL
    timeout: int = DEFAULT_TIMEOUT_SECONDS
    max_rate_limit_retries: int = 2

    def __repr__(self) -> str:
        return f"ModelConfig(model={self.model!r}, api_key='***', timeout={self.timeout})"


def _read_streamlit_secret(key: str) -> str:
    """Safely read a secret from st.secrets if Streamlit is available and configured."""
    try:
        import streamlit as st

        val = st.secrets.get(key, "")
        return str(val).strip() if val else ""
    except Exception:  # noqa: BLE001
        return ""


def load_model_config(env_path: Path = Path(".env")) -> ModelConfig:
    """Load LLM API key and model name from env, .env, or Streamlit secrets."""
    env_vars = load_env_file(env_path)
    api_key = (
        os.environ.get("LLM_API_KEY", "").strip()
        or env_vars.get("LLM_API_KEY", "").strip()
        or _read_streamlit_secret("LLM_API_KEY")
    )
    if not api_key or api_key == "your_api_key_here":
        raise PredictionError(
            "Missing LLM API key. Set LLM_API_KEY in your .env file or Streamlit secrets."
        )

    model = (
        os.environ.get("LLM_MODEL", "").strip()
        or env_vars.get("LLM_MODEL", "").strip()
        or _read_streamlit_secret("LLM_MODEL")
        or DEFAULT_MODEL
    )
    return ModelConfig(api_key=api_key, model=model)


def validate_review_text(text: str) -> str:
    """Validate and clean raw review text; raises ValueError on empty or overly long input."""
    if text is None or not isinstance(text, str):
        raise ValueError("Review text must be a non-empty string.")
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Review text cannot be empty. Please enter a review.")
    if len(cleaned) > MAX_REVIEW_CHARS:
        raise ValueError(
            f"Review is too long ({len(cleaned)} characters). "
            f"Please keep it under {MAX_REVIEW_CHARS} characters."
        )
    return cleaned


def _extract_confidence(raw_text: str) -> float:
    """Extract and clamp confidence score from raw LLM JSON output."""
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
        conf = float(data.get("confidence", DEFAULT_CONFIDENCE_FALLBACK))
        if conf != conf:  # NaN check
            return DEFAULT_CONFIDENCE_FALLBACK
        return round(max(0.0, min(1.0, conf)), 4)
    except Exception:  # noqa: BLE001
        return DEFAULT_CONFIDENCE_FALLBACK


def _call_gemini_for_app(comment: str, config: ModelConfig) -> tuple[str, float]:
    """Call Gemini REST API with anonymized text and user-safe error handling."""
    url = (
        f"{GEMINI_API_BASE}/{urllib.parse.quote(config.model)}:generateContent"
        f"?key={urllib.parse.quote(config.api_key)}"
    )
    payload: dict[str, Any] = {
        "system_instruction": {"parts": [{"text": APP_SYSTEM_PROMPT}]},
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

    for attempt in range(config.max_rate_limit_retries + 1):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=config.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                if attempt < config.max_rate_limit_retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise PredictionError(
                    "Rate limit reached from the LLM API (HTTP 429). "
                    "Please wait a moment and try again."
                ) from exc
            if exc.code in (401, 403):
                raise PredictionError(
                    "Authentication failed with the LLM API. "
                    "Please check your LLM_API_KEY in .env or Streamlit secrets."
                ) from exc
            raise PredictionError(
                f"LLM API returned an error (HTTP {exc.code}). Please try again."
            ) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise PredictionError(
                "Could not reach the LLM API (network error or timeout). Please try again."
            ) from exc
        except json.JSONDecodeError as exc:
            raise PredictionError("Received malformed response from the LLM API.") from exc
    else:
        raise PredictionError("Rate limit reached from the LLM API. Please try again.")

    candidates = body.get("candidates") or []
    if not candidates:
        raise PredictionError("The LLM API returned no prediction candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    raw_text = "".join(str(p.get("text", "")) for p in parts).strip()
    if not raw_text:
        raise PredictionError("The LLM API returned an empty response.")
    return raw_text, latency_ms


def predict(text: str, config: ModelConfig | None = None) -> dict[str, Any]:
    """Validate, anonymize, and classify one Indonesian review.

    Returns a dictionary with keys:
      - sentiment: str in VALID_SENTIMENTS
      - topics: list[str] with items in VALID_TOPICS
      - confidence: float in [0.0, 1.0]
      - anonymized_text: str (PII-masked text sent to the API)
      - latency_ms: float
      - model: str
    """
    cleaned = validate_review_text(text)
    anonymized = anonymize_text(cleaned)
    if not anonymized.strip():
        raise ValueError("Review text cannot be empty after removing personal info.")

    active_config = config if config is not None else load_model_config()

    last_error = ""
    total_latency_ms = 0.0
    for _attempt in (1, 2):
        raw_text, latency_ms = _call_gemini_for_app(anonymized, active_config)
        total_latency_ms += latency_ms
        sentiment, topics, is_valid, err = parse_and_validate_response(raw_text)
        if is_valid and sentiment in VALID_SENTIMENTS and all(t in VALID_TOPICS for t in topics):
            return {
                "sentiment": sentiment,
                "topics": topics,
                "confidence": _extract_confidence(raw_text),
                "anonymized_text": anonymized,
                "latency_ms": round(total_latency_ms, 2),
                "model": active_config.model,
            }
        last_error = err

    raise PredictionError(
        f"LLM returned invalid labels after retry ({last_error}). Please try again."
    )
