"""Compare Day 4 Baseline vs Day 5 LLM predictions and export disagreements."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def normalize_topics(raw: str) -> list[str]:
    """Parse JSON topic list string into a sorted list of unique strings."""
    if not raw or raw.strip() in ("", "[]"):
        return []
    parsed = json.loads(raw)
    return sorted({str(t).strip() for t in parsed if str(t).strip()})


def load_csv_by_id(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return {row["review_id"].strip(): row for row in csv.DictReader(f)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Baseline vs LLM results.")
    parser.add_argument("--truth", type=Path, default=Path("data/processed/test_labels.csv"))
    parser.add_argument("--baseline-metrics", type=Path, default=Path("results/baseline_metrics.json"))
    parser.add_argument("--llm-metrics", type=Path, default=Path("results/llm_metrics.json"))
    parser.add_argument("--baseline-preds", type=Path, default=Path("results/baseline_test_predictions.csv"))
    parser.add_argument("--llm-preds", type=Path, default=Path("results/llm_test_predictions.csv"))
    parser.add_argument("--disagreements-out", type=Path, default=Path("results/model_disagreements.csv"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/model_comparison.json"))
    args = parser.parse_args()

    base_m = json.loads(args.baseline_metrics.read_text(encoding="utf-8"))
    llm_m = json.loads(args.llm_metrics.read_text(encoding="utf-8"))

    truth_by_id = load_csv_by_id(args.truth)
    base_by_id = load_csv_by_id(args.baseline_preds)
    llm_by_id = load_csv_by_id(args.llm_preds)

    # Compute LLM token & cost stats from predictions CSV
    llm_rows = list(llm_by_id.values())
    n_llm = len(llm_rows)
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in llm_rows)
    total_in = sum(int(r.get("input_tokens") or 0) for r in llm_rows)
    total_out = sum(int(r.get("output_tokens") or 0) for r in llm_rows)
    n_failed = sum(1 for r in llm_rows if str(r.get("failed", "")).lower() == "true")
    llm_cost_per_1k = (total_cost / n_llm) * 1000.0 if n_llm else 0.0

    # Find disagreements
    disagreements: list[dict[str, Any]] = []
    sent_disagree = 0
    topic_disagree = 0
    base_right_on_disagree = 0
    llm_right_on_disagree = 0

    for rid, t_row in truth_by_id.items():
        b_row = base_by_id[rid]
        l_row = llm_by_id[rid]

        t_sent = t_row["sentiment"].strip()
        b_sent = b_row["pred_sentiment"].strip()
        l_sent = l_row["pred_sentiment"].strip()

        t_top = normalize_topics(t_row["topics"])
        b_top = normalize_topics(b_row["pred_topics"])
        l_top = normalize_topics(l_row["pred_topics"])

        s_diff = b_sent != l_sent
        t_diff = b_top != l_top
        if s_diff or t_diff:
            if s_diff:
                sent_disagree += 1
            if t_diff:
                topic_disagree += 1
            b_exact = (b_sent == t_sent) and (b_top == t_top)
            l_exact = (l_sent == t_sent) and (l_top == t_top)
            if b_exact:
                base_right_on_disagree += 1
            if l_exact:
                llm_right_on_disagree += 1

            disagreements.append(
                {
                    "review_id": rid,
                    "comment": t_row["comment"],
                    "true_sentiment": t_sent,
                    "baseline_sentiment": b_sent,
                    "llm_sentiment": l_sent,
                    "sentiment_disagree": s_diff,
                    "true_topics": json.dumps(t_top),
                    "baseline_topics": json.dumps(b_top),
                    "llm_topics": json.dumps(l_top),
                    "topics_disagree": t_diff,
                    "baseline_exact_match": b_exact,
                    "llm_exact_match": l_exact,
                }
            )

    args.disagreements_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "review_id",
        "comment",
        "true_sentiment",
        "baseline_sentiment",
        "llm_sentiment",
        "sentiment_disagree",
        "true_topics",
        "baseline_topics",
        "llm_topics",
        "topics_disagree",
        "baseline_exact_match",
        "llm_exact_match",
    ]
    with args.disagreements_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(disagreements)

    comparison = {
        "n_reviews": len(truth_by_id),
        "baseline": {
            "sentiment_macro_f1": base_m["sentiment"]["macro_f1"],
            "sentiment_accuracy": base_m["sentiment"]["accuracy"],
            "topic_micro_f1": base_m["topics"]["micro_f1"],
            "topic_macro_f1": base_m["topics"]["macro_f1"],
            "ms_per_review": base_m["timing"]["ms_per_review"],
            "seconds_per_review": base_m["timing"]["seconds_per_review"],
            "cost_per_1000_usd": 0.0,
            "total_wrong_rows": base_m["errors"]["total_wrong_rows"],
        },
        "llm": {
            "sentiment_macro_f1": llm_m["sentiment"]["macro_f1"],
            "sentiment_accuracy": llm_m["sentiment"]["accuracy"],
            "topic_micro_f1": llm_m["topics"]["micro_f1"],
            "topic_macro_f1": llm_m["topics"]["macro_f1"],
            "ms_per_review": llm_m["timing"]["ms_per_review"],
            "seconds_per_review": llm_m["timing"]["seconds_per_review"],
            "cost_per_1000_usd": round(llm_cost_per_1k, 6),
            "total_cost_100_usd": round(total_cost, 6),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "failed_reviews": n_failed,
            "total_wrong_rows": llm_m["errors"]["total_wrong_rows"],
        },
        "disagreements": {
            "total": len(disagreements),
            "sentiment_disagreements": sent_disagree,
            "topic_disagreements": topic_disagree,
            "baseline_exact_match_on_disagree": base_right_on_disagree,
            "llm_exact_match_on_disagree": llm_right_on_disagree,
        },
    }
    args.summary_out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    b = comparison["baseline"]
    l = comparison["llm"]
    print("=== Model Comparison (Test Set N=100) ===")
    print(f"| Metric | Baseline (TF-IDF + LogReg) | LLM (gemini-3.5-flash-lite) | PRD Target |")
    print(f"|---|---:|---:|---|")
    print(f"| Sentiment macro-F1 | {b['sentiment_macro_f1']:.4f} | {l['sentiment_macro_f1']:.4f} | >= 0.75 |")
    print(f"| Topic micro-F1 | {b['topic_micro_f1']:.4f} | {l['topic_micro_f1']:.4f} | >= 0.60 |")
    print(f"| Time per review | {b['ms_per_review']:.2f} ms ({b['seconds_per_review']:.4f} s) | {l['ms_per_review']:.2f} ms ({l['seconds_per_review']:.4f} s) | < 5.0 s |")
    print(f"| Cost per 1,000 reviews | ${b['cost_per_1000_usd']:.4f} | ${l['cost_per_1000_usd']:.4f} | Reported |")
    print(f"| Total wrong rows | {b['total_wrong_rows']} | {l['total_wrong_rows']} | - |")
    print(f"\nDisagreements: {len(disagreements)} total (sentiment: {sent_disagree}, topics: {topic_disagree})")
    print(f"On disagreements -> Baseline exact match: {base_right_on_disagree}, LLM exact match: {llm_right_on_disagree}")
    print(f"Saved disagreements CSV to: {args.disagreements_out}")
    print(f"Saved comparison JSON to:   {args.summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
