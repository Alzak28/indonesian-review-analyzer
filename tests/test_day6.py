"""Unit tests for Day 6 predict function and CSV handling."""

from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest.mock import patch

import pandas as pd

from src.csv_handler import (
    MAX_CSV_ROWS,
    detect_review_column,
    prepare_csv_rows,
    process_reviews_batch,
    read_uploaded_csv,
)
from src.llm_classifier import VALID_SENTIMENTS, VALID_TOPICS
from src.predictor import (
    MAX_REVIEW_CHARS,
    ModelConfig,
    PredictionError,
    predict,
)


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestPredictFunction(unittest.TestCase):
    def setUp(self) -> None:
        self.config = ModelConfig(
            api_key="test-secret-key-do-not-leak",
            model="gemini-3.5-flash-lite",
            timeout=5,
            max_rate_limit_retries=0,
        )

    def test_valid_labels_and_multi_topics(self) -> None:
        api_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "sentiment": "negative",
                                        "topics": ["product quality", "shipping"],
                                        "confidence": 0.92,
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }

        with patch("urllib.request.urlopen", return_value=_FakeResponse(api_payload)):
            result = predict("Barang rusak dan pengiriman sangat lama!", config=self.config)

        self.assertIn(result["sentiment"], VALID_SENTIMENTS)
        self.assertEqual(result["sentiment"], "negative")
        self.assertTrue(all(t in VALID_TOPICS for t in result["topics"]))
        self.assertEqual(result["topics"], ["product quality", "shipping"])
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)

    def test_empty_input_raises_value_error(self) -> None:
        for bad in ("", "   ", "\n\t"):
            with self.assertRaises(ValueError):
                predict(bad, config=self.config)

    def test_very_long_input_raises_value_error(self) -> None:
        too_long = "bagus " * ((MAX_REVIEW_CHARS // 6) + 20)
        with self.assertRaises(ValueError):
            predict(too_long, config=self.config)

    def test_anonymizes_pii_before_api_call(self) -> None:
        captured_bodies: list[str] = []

        def _fake_urlopen(req, timeout=5):  # noqa: ANN001
            captured_bodies.append(req.data.decode("utf-8"))
            return _FakeResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {
                                        "text": json.dumps(
                                            {
                                                "sentiment": "positive",
                                                "topics": ["service"],
                                                "confidence": 0.88,
                                            }
                                        )
                                    }
                                ]
                            }
                        }
                    ]
                }
            )

        raw = "Hubungi 081234567890 atau budi@example.com, kak Budi puas!"
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            result = predict(raw, config=self.config)

        sent_payload = captured_bodies[0]
        self.assertNotIn("081234567890", sent_payload)
        self.assertNotIn("budi@example.com", sent_payload)
        self.assertNotIn("kak Budi", sent_payload)
        self.assertIn("[PHONE]", result["anonymized_text"])
        self.assertIn("[EMAIL]", result["anonymized_text"])
        self.assertIn("[NAME]", result["anonymized_text"])

    def test_rate_limit_error_handled_without_leaking_key(self) -> None:
        err = urllib.error.HTTPError(
            url="https://example.com?key=test-secret-key-do-not-leak",
            code=429,
            msg="Too Many Requests",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"rate limited"),
        )
        with patch("urllib.request.urlopen", side_effect=err):
            with self.assertRaises(PredictionError) as ctx:
                predict("Produk bagus sekali", config=self.config)

        self.assertIn("429", str(ctx.exception))
        self.assertNotIn("test-secret-key-do-not-leak", str(ctx.exception))


class TestCSVHandling(unittest.TestCase):
    def test_missing_column_raises_value_error(self) -> None:
        df = pd.DataFrame({"rating": ["5", "1"], "user": ["a", "b"]})
        self.assertIsNone(detect_review_column(list(df.columns)))
        with self.assertRaises(ValueError):
            prepare_csv_rows(df, "comment")

    def test_detect_review_column(self) -> None:
        self.assertEqual(detect_review_column(["id", "Review_Text", "stars"]), "Review_Text")
        self.assertEqual(detect_review_column(["ulasan", "rating"]), "ulasan")
        self.assertIsNone(detect_review_column(["col_a", "col_b"]))

    def test_empty_and_bad_rows_reported_and_anonymized(self) -> None:
        csv_bytes = (
            "id,ulasan\n"
            "1,Barang bagus banget\n"
            "2,   \n"
            "3,nan\n"
            "4,Hubungi 081234567890 untuk komplain\n"
        ).encode("utf-8")
        df = read_uploaded_csv(csv_bytes)
        prepared = prepare_csv_rows(df, "ulasan")

        self.assertEqual(len(prepared.valid_rows), 2)
        self.assertEqual(len(prepared.bad_rows), 2)
        self.assertEqual(prepared.bad_rows[0]["row_number"], 2)
        self.assertEqual(prepared.bad_rows[1]["row_number"], 3)
        self.assertNotIn("081234567890", prepared.valid_rows[1].anonymized_text)
        self.assertIn("[PHONE]", prepared.valid_rows[1].anonymized_text)

    def test_max_500_rows_cap(self) -> None:
        df = pd.DataFrame({"comment": [f"Review ke {i}" for i in range(MAX_CSV_ROWS + 25)]})
        prepared = prepare_csv_rows(df, "comment")
        self.assertEqual(len(prepared.valid_rows), MAX_CSV_ROWS)
        self.assertEqual(prepared.truncated_count, 25)

    def test_session_caching_skips_duplicate_reviews(self) -> None:
        df = pd.DataFrame({"comment": ["Bagus banget", "Bagus banget", "Pengiriman lama"]})
        prepared = prepare_csv_rows(df, "comment")
        cache: dict = {}
        calls: list[str] = []

        def _fake_predict(text: str) -> dict:
            calls.append(text)
            return {
                "sentiment": "positive" if "Bagus" in text else "negative",
                "topics": ["shipping"] if "Pengiriman" in text else [],
                "confidence": 0.9,
            }

        batch = process_reviews_batch(prepared.valid_rows, cache=cache, predict_fn=_fake_predict)
        self.assertEqual(len(batch.records), 3)
        self.assertEqual(batch.api_calls, 2)
        self.assertEqual(batch.cache_hits, 1)
        self.assertEqual(len(calls), 2)

    def test_session_api_limit_stops_uncached_calls(self) -> None:
        df = pd.DataFrame({"comment": ["Bagus", "Bagus", "Lama", "Mahal"]})
        prepared = prepare_csv_rows(df, "comment")
        cache: dict = {}

        def _fake_predict(text: str) -> dict:
            return {"sentiment": "neutral", "topics": [], "confidence": 0.8}

        batch = process_reviews_batch(
            prepared.valid_rows,
            cache=cache,
            predict_fn=_fake_predict,
            max_api_calls=1,
        )
        self.assertTrue(batch.limit_reached)
        self.assertEqual(batch.api_calls, 1)
        self.assertEqual(batch.cache_hits, 1)
        self.assertEqual(len(batch.records), 2)


if __name__ == "__main__":
    unittest.main()
