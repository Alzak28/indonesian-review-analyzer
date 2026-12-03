"""Model-agnostic evaluation script for Indonesian Review Analyzer.

Works with any model's predictions CSV (TF-IDF baseline, LLM, IndoBERT, etc.).
Expected predictions CSV columns:
  - review_id
  - pred_sentiment  (one of: positive, neutral, negative)
  - pred_topics     (JSON list string, e.g. '["shipping", "packaging"]' or '[]')
  - latency_ms      (optional per-review inference time in milliseconds)

Outputs:
  - Sentiment macro-F1, per-class precision/recall/F1 + support, confusion matrix
  - Topic micro-F1 and per-topic precision/recall/F1 + example counts
  - Average time per review (ms and seconds)
  - CSV of wrong predictions (sentiment mismatch and/or topic mismatch)
  - Optional JSON metrics report
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import MultiLabelBinarizer

VALID_SENTIMENTS = ["positive", "neutral", "negative"]
VALID_TOPICS = [
    "product quality",
    "shipping",
    "packaging",
    "price",
    "service",
    "other",
]

DEFAULT_TRUTH_PATH = Path("data/processed/test_labels.csv")


def parse_topics(value: object) -> list[str]:
    """Parse a serialized topic list into a deduplicated sorted list of valid topics."""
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
        raise ValueError(f"Expected list for topics, got {value!r}")
    seen: list[str] = []
    for item in parsed:
        topic = str(item).strip()
        if topic and topic not in seen:
            seen.append(topic)
    return seen


def evaluate_predictions(
    truth_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    total_time_sec: float | None = None,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Evaluate predictions against ground truth and return (metrics_dict, wrong_df)."""
    merged = truth_df[["review_id", "comment", "sentiment", "topics"]].merge(
        pred_df,
        on="review_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(truth_df):
        raise ValueError(
            f"Prediction count mismatch: truth has {len(truth_df)} rows, "
            f"matched {len(merged)} rows by review_id."
        )

    y_true_sent = merged["sentiment"].astype(str).str.strip().tolist()
    y_pred_sent = merged["pred_sentiment"].astype(str).str.strip().tolist()

    sent_macro_f1 = float(
        f1_score(
            y_true_sent,
            y_pred_sent,
            labels=VALID_SENTIMENTS,
            average="macro",
            zero_division=0,
        )
    )
    sent_report = classification_report(
        y_true_sent,
        y_pred_sent,
        labels=VALID_SENTIMENTS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_sent, y_pred_sent, labels=VALID_SENTIMENTS)

    true_topics_list = [parse_topics(v) for v in merged["topics"]]
    pred_topics_list = [parse_topics(v) for v in merged["pred_topics"]]

    mlb = MultiLabelBinarizer(classes=VALID_TOPICS)
    y_true_top = mlb.fit_transform(true_topics_list)
    y_pred_top = mlb.transform(pred_topics_list)

    topic_micro_f1 = float(
        f1_score(y_true_top, y_pred_top, average="micro", zero_division=0)
    )
    topic_macro_f1 = float(
        f1_score(y_true_top, y_pred_top, average="macro", zero_division=0)
    )
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_top,
        y_pred_top,
        average=None,
        zero_division=0,
    )
    per_topic = {}
    for idx, topic in enumerate(VALID_TOPICS):
        per_topic[topic] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
            "predicted_count": int(y_pred_top[:, idx].sum()),
        }

    # Timing per review
    time_per_review_sec: float | None = None
    if "latency_ms" in merged.columns and merged["latency_ms"].notna().all():
        time_per_review_sec = float(merged["latency_ms"].astype(float).mean() / 1000.0)
    elif total_time_sec is not None and len(merged) > 0:
        time_per_review_sec = float(total_time_sec / len(merged))

    # Wrong predictions DataFrame
    wrong_rows = []
    for idx, row in merged.iterrows():
        t_sent = str(row["sentiment"]).strip()
        p_sent = str(row["pred_sentiment"]).strip()
        t_top = sorted(true_topics_list[idx])
        p_top = sorted(pred_topics_list[idx])
        sent_ok = t_sent == p_sent
        top_ok = t_top == p_top
        if not sent_ok or not top_ok:
            wrong_rows.append(
                {
                    "review_id": row["review_id"],
                    "comment": row["comment"],
                    "true_sentiment": t_sent,
                    "pred_sentiment": p_sent,
                    "sentiment_correct": sent_ok,
                    "true_topics": json.dumps(t_top),
                    "pred_topics": json.dumps(p_top),
                    "topics_correct": top_ok,
                }
            )
    wrong_df = pd.DataFrame(wrong_rows)

    per_sentiment = {
        label: {
            "precision": round(float(sent_report[label]["precision"]), 4),
            "recall": round(float(sent_report[label]["recall"]), 4),
            "f1": round(float(sent_report[label]["f1-score"]), 4),
            "support": int(sent_report[label]["support"]),
        }
        for label in VALID_SENTIMENTS
    }

    metrics: dict[str, object] = {
        "n_reviews": len(merged),
        "sentiment": {
            "macro_f1": round(sent_macro_f1, 4),
            "accuracy": round(float(sent_report["accuracy"]), 4),
            "per_class": per_sentiment,
            "confusion_matrix_labels": VALID_SENTIMENTS,
            "confusion_matrix": cm.tolist(),
        },
        "topics": {
            "micro_f1": round(topic_micro_f1, 4),
            "macro_f1": round(topic_macro_f1, 4),
            "per_topic": per_topic,
        },
        "timing": {
            "seconds_per_review": (
                round(time_per_review_sec, 6) if time_per_review_sec is not None else None
            ),
            "ms_per_review": (
                round(time_per_review_sec * 1000.0, 4)
                if time_per_review_sec is not None
                else None
            ),
        },
        "errors": {
            "total_wrong_rows": len(wrong_df),
            "sentiment_wrong": int(sum(not r["sentiment_correct"] for r in wrong_rows)),
            "topics_wrong": int(sum(not r["topics_correct"] for r in wrong_rows)),
        },
    }
    return metrics, wrong_df


def print_report(metrics: dict[str, object]) -> None:
    """Print a human-readable evaluation summary to stdout."""
    sent = metrics["sentiment"]
    topics = metrics["topics"]
    timing = metrics["timing"]
    errors = metrics["errors"]

    print(f"=== Evaluation Report (N={metrics['n_reviews']}) ===")
    print(f"\n[Sentiment] Macro-F1: {sent['macro_f1']:.4f} | Accuracy: {sent['accuracy']:.4f}")
    print("  Per-class:")
    for label in VALID_SENTIMENTS:
        s = sent["per_class"][label]
        print(
            f"    {label:10s} P={s['precision']:.4f}  R={s['recall']:.4f}  "
            f"F1={s['f1']:.4f}  (n={s['support']})"
        )

    print("  Confusion Matrix (rows=true, cols=pred):")
    header = "              " + "  ".join(f"{l:>8s}" for l in VALID_SENTIMENTS)
    print(header)
    for label, row in zip(VALID_SENTIMENTS, sent["confusion_matrix"]):
        print(f"    {label:10s}" + "  ".join(f"{val:8d}" for val in row))

    print(f"\n[Topics] Micro-F1: {topics['micro_f1']:.4f} | Macro-F1: {topics['macro_f1']:.4f}")
    print("  Per-topic:")
    for topic in VALID_TOPICS:
        t = topics["per_topic"][topic]
        print(
            f"    {topic:16s} P={t['precision']:.4f}  R={t['recall']:.4f}  "
            f"F1={t['f1']:.4f}  (true={t['support']}, pred={t['predicted_count']})"
        )

    if timing["seconds_per_review"] is not None:
        print(
            f"\n[Timing] {timing['ms_per_review']:.4f} ms/review "
            f"({timing['seconds_per_review']:.6f} s/review)"
        )

    print(
        f"\n[Errors] {errors['total_wrong_rows']} rows with any error "
        f"(sentiment wrong: {errors['sentiment_wrong']}, topics wrong: {errors['topics_wrong']})"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate review predictions against ground truth.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to predictions CSV.")
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH_PATH, help="Path to ground-truth CSV.")
    parser.add_argument("--errors-out", type=Path, default=Path("results/wrong_predictions.csv"))
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--total-time-sec", type=float, default=None)
    args = parser.parse_args()

    truth_df = pd.read_csv(args.truth, encoding="utf-8")
    pred_df = pd.read_csv(args.predictions, encoding="utf-8")

    metrics, wrong_df = evaluate_predictions(
        truth_df,
        pred_df,
        total_time_sec=args.total_time_sec,
    )
    print_report(metrics)

    args.errors_out.parent.mkdir(parents=True, exist_ok=True)
    wrong_df.to_csv(args.errors_out, index=False, encoding="utf-8")
    print(f"\nSaved wrong predictions CSV to: {args.errors_out}")

    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Saved metrics JSON to: {args.metrics_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
