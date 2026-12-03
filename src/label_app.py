"""Streamlit labeling app for Indonesian Review Analyzer (Day 2 & Day 3).

Supports:
- Train Set (300 reviews): displays LLM suggestions from `train_suggestions.csv`
  for human review (never auto-accepted), saves final human labels separately to
  `train_labels.csv`, tracks whether suggestions were changed, and shows progress + summary.
- Test Set (100 reviews): strictly manual labeling with no suggested or pre-filled
  labels, saved in its own `test_labels.csv` file.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from check_split_overlap import check_split_overlap

TRAIN_REVIEWS_PATH = Path("data/processed/train_reviews.csv")
TRAIN_SUGGESTIONS_PATH = Path("data/processed/train_suggestions.csv")
TRAIN_LABELS_PATH = Path("data/processed/train_labels.csv")

TEST_REVIEWS_PATH = Path("data/processed/test_reviews.csv")
TEST_LABELS_PATH = Path("data/processed/test_labels.csv")

SENTIMENTS = ["positive", "neutral", "negative"]
TOPICS = [
    "product quality",
    "shipping",
    "packaging",
    "price",
    "service",
    "other",
]

TRAIN_LABEL_COLUMNS = [
    "review_id",
    "comment",
    "sentiment",
    "topics",
    "suggested_sentiment",
    "suggested_topics",
    "suggestion_valid",
    "changed_sentiment",
    "changed_topics",
    "changed",
    "labeled_at",
]

TEST_LABEL_COLUMNS = ["review_id", "comment", "sentiment", "topics", "labeled_at"]


def _parse_topics(raw_topics: object) -> list[str]:
    if isinstance(raw_topics, list):
        return [str(t) for t in raw_topics]
    if isinstance(raw_topics, str) and raw_topics.strip():
        try:
            parsed = json.loads(raw_topics)
            if isinstance(parsed, list):
                return [str(t) for t in parsed]
        except json.JSONDecodeError:
            return []
    return []


def _to_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes"}


def load_reviews(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        st.error(
            f"{label} reviews file not found at `{path}`. "
            "Run `python src/clean_and_split.py` first."
        )
        st.stop()
    return pd.read_csv(path, encoding="utf-8")


def load_suggestions() -> dict[str, dict[str, Any]]:
    if not TRAIN_SUGGESTIONS_PATH.exists():
        return {}
    df = pd.read_csv(TRAIN_SUGGESTIONS_PATH, encoding="utf-8")
    suggestions: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        rid = str(row["review_id"])
        suggestions[rid] = {
            "suggested_sentiment": str(row.get("suggested_sentiment", "") or ""),
            "suggested_topics": _parse_topics(row.get("suggested_topics", "[]")),
            "is_valid": _to_bool(row.get("is_valid", False)),
            "validation_error": str(row.get("validation_error", "") or ""),
            "raw_output": str(row.get("raw_output", "") or ""),
            "model": str(row.get("model", "") or ""),
        }
    return suggestions


def load_saved_labels(path: Path, is_train: bool) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    df = pd.read_csv(path, encoding="utf-8")
    saved: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        rid = str(row["review_id"])
        entry: dict[str, Any] = {
            "review_id": rid,
            "comment": str(row["comment"]),
            "sentiment": str(row["sentiment"]),
            "topics": _parse_topics(row.get("topics", "[]")),
            "labeled_at": str(row.get("labeled_at", "")),
        }
        if is_train:
            entry.update(
                {
                    "suggested_sentiment": str(row.get("suggested_sentiment", "") or ""),
                    "suggested_topics": _parse_topics(row.get("suggested_topics", "[]")),
                    "suggestion_valid": _to_bool(row.get("suggestion_valid", False)),
                    "changed_sentiment": _to_bool(row.get("changed_sentiment", False)),
                    "changed_topics": _to_bool(row.get("changed_topics", False)),
                    "changed": _to_bool(row.get("changed", False)),
                }
            )
        saved[rid] = entry
    return saved


def save_labels(
    reviews_df: pd.DataFrame,
    saved: dict[str, dict[str, Any]],
    path: Path,
    is_train: bool,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered_rows = []
    for _, row in reviews_df.iterrows():
        rid = str(row["review_id"])
        if rid in saved:
            entry = saved[rid]
            row_out: dict[str, Any] = {
                "review_id": rid,
                "comment": entry["comment"],
                "sentiment": entry["sentiment"],
                "topics": json.dumps(entry["topics"], ensure_ascii=False),
                "labeled_at": entry["labeled_at"],
            }
            if is_train:
                row_out.update(
                    {
                        "suggested_sentiment": entry.get("suggested_sentiment", ""),
                        "suggested_topics": json.dumps(
                            entry.get("suggested_topics", []), ensure_ascii=False
                        ),
                        "suggestion_valid": bool(entry.get("suggestion_valid", False)),
                        "changed_sentiment": bool(entry.get("changed_sentiment", False)),
                        "changed_topics": bool(entry.get("changed_topics", False)),
                        "changed": bool(entry.get("changed", False)),
                    }
                )
            ordered_rows.append(row_out)

    cols = TRAIN_LABEL_COLUMNS if is_train else TEST_LABEL_COLUMNS
    out_df = pd.DataFrame(ordered_rows, columns=cols)
    out_df.to_csv(path, index=False, encoding="utf-8")


def first_unlabeled_index(reviews_df: pd.DataFrame, saved: dict[str, dict[str, Any]]) -> int:
    for idx, row in reviews_df.iterrows():
        if str(row["review_id"]) not in saved:
            return int(idx)
    return 0


def render_summary(saved: dict[str, dict[str, Any]], is_train: bool) -> None:
    with st.expander("Labeling Summary & Distributions", expanded=False):
        if not saved:
            st.info("No reviews labeled yet in this split.")
            return

        total_labeled = len(saved)
        sentiment_counts = Counter(str(v["sentiment"]) for v in saved.values())
        topic_counts: Counter[str] = Counter()
        no_topic_count = 0
        for v in saved.values():
            topics = v.get("topics") or []
            if not topics:
                no_topic_count += 1
            for t in topics:
                topic_counts[str(t)] += 1

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Sentiment Distribution**")
            sent_rows = [
                {
                    "Sentiment": s,
                    "Count": sentiment_counts.get(s, 0),
                    "Share": f"{(sentiment_counts.get(s, 0) / total_labeled) * 100:.1f}%",
                }
                for s in SENTIMENTS
            ]
            st.dataframe(pd.DataFrame(sent_rows), hide_index=True, use_container_width=True)

        with col2:
            st.markdown("**Topic Distribution**")
            topic_rows = [
                {
                    "Topic": t,
                    "Count": topic_counts.get(t, 0),
                    "Share": f"{(topic_counts.get(t, 0) / total_labeled) * 100:.1f}%",
                }
                for t in TOPICS
            ]
            topic_rows.append(
                {
                    "Topic": "(no complaints)",
                    "Count": no_topic_count,
                    "Share": f"{(no_topic_count / total_labeled) * 100:.1f}%",
                }
            )
            st.dataframe(pd.DataFrame(topic_rows), hide_index=True, use_container_width=True)

        if is_train:
            with_valid_sug = [v for v in saved.values() if v.get("suggestion_valid")]
            st.markdown("**LLM Suggestion Change Rate**")
            if not with_valid_sug:
                st.caption("No labeled reviews with valid LLM suggestions yet.")
            else:
                changed_total = sum(1 for v in with_valid_sug if v.get("changed"))
                changed_sent = sum(1 for v in with_valid_sug if v.get("changed_sentiment"))
                changed_top = sum(1 for v in with_valid_sug if v.get("changed_topics"))
                n_sug = len(with_valid_sug)
                m1, m2, m3 = st.columns(3)
                m1.metric(
                    "Changed (Any)",
                    f"{changed_total} / {n_sug}",
                    f"{(changed_total / n_sug) * 100:.1f}%",
                )
                m2.metric(
                    "Changed Sentiment",
                    f"{changed_sent} / {n_sug}",
                    f"{(changed_sent / n_sug) * 100:.1f}%",
                )
                m3.metric(
                    "Changed Topics",
                    f"{changed_top} / {n_sug}",
                    f"{(changed_top / n_sug) * 100:.1f}%",
                )


def main() -> None:
    st.set_page_config(page_title="Indonesian Review Analyzer — Labeling", layout="centered")

    with st.sidebar:
        st.header("Dataset Split")
        mode = st.radio(
            "Select split to label:",
            options=["Train Set (300)", "Test Set (100)"],
            index=0,
        )
        is_train = mode == "Train Set (300)"

        try:
            overlap = check_split_overlap(TRAIN_REVIEWS_PATH, TEST_REVIEWS_PATH)
            if overlap["is_clean"]:
                st.success("Split check: 0 train/test overlap")
            else:
                st.error(
                    f"Overlap detected! IDs: {len(overlap['overlapping_ids'])}, "
                    f"Texts: {len(overlap['overlapping_texts'])}"
                )
        except FileNotFoundError as exc:
            st.warning(str(exc))

    if is_train:
        st.title("Indonesian Review Analyzer — Train Set Labeling")
        st.caption(
            "300 training reviews. LLM suggestions are shown for review only — "
            "never auto-accepted. Final labels are saved separately to `train_labels.csv`."
        )
        reviews_path = TRAIN_REVIEWS_PATH
        labels_path = TRAIN_LABELS_PATH
        idx_key = "train_idx"
        suggestions = load_suggestions()
    else:
        st.title("Indonesian Review Analyzer — Test Set Labeling")
        st.caption(
            "Manual labeling only (100 test reviews). No suggested or pre-filled labels. "
            "Saved separately to `test_labels.csv`."
        )
        reviews_path = TEST_REVIEWS_PATH
        labels_path = TEST_LABELS_PATH
        idx_key = "test_idx"
        suggestions = {}

    reviews_df = load_reviews(reviews_path, "Train" if is_train else "Test")
    total = len(reviews_df)
    saved = load_saved_labels(labels_path, is_train=is_train)

    if idx_key not in st.session_state:
        st.session_state[idx_key] = first_unlabeled_index(reviews_df, saved)

    labeled_count = len(saved)
    st.progress(labeled_count / total if total else 0.0)
    if is_train:
        valid_sug_count = sum(1 for s in suggestions.values() if s.get("is_valid"))
        st.write(
            f"**Progress:** {labeled_count} / {total} reviews labeled "
            f"| **LLM suggestions loaded:** {len(suggestions)} / {total} ({valid_sug_count} valid)"
        )
        if not suggestions:
            st.info(
                "No LLM suggestions found yet. Run `python src/suggest_train_labels.py` "
                "to generate suggestions, or label manually below."
            )
    else:
        st.write(f"**Progress:** {labeled_count} / {total} reviews labeled")

    if labeled_count == total and total > 0:
        st.success(f"All {total} reviews in this split are labeled! Saved to `{labels_path}`.")

    render_summary(saved, is_train=is_train)

    idx = max(0, min(int(st.session_state[idx_key]), total - 1))
    row = reviews_df.iloc[idx]
    review_id = str(row["review_id"])
    comment = str(row["comment"])
    existing = saved.get(review_id)
    suggestion = suggestions.get(review_id) if is_train else None

    st.divider()
    status_badge = "Labeled" if existing else "Unlabeled"
    st.subheader(f"Review {idx + 1} of {total} (`{review_id}` — {status_badge})")
    st.info(comment)

    has_valid_suggestion = bool(suggestion and suggestion.get("is_valid"))
    if is_train:
        if suggestion is None:
            st.caption("LLM Suggestion: *Not generated yet for this review.*")
        elif has_valid_suggestion:
            sug_sent = suggestion["suggested_sentiment"]
            sug_topics = suggestion["suggested_topics"]
            topics_str = ", ".join(f"`{t}`" for t in sug_topics) if sug_topics else "`[]` (no complaints)"
            st.markdown(
                f"**LLM Suggestion ({suggestion.get('model', 'LLM')}):** "
                f"Sentiment = `{sug_sent}` | Topics = {topics_str}"
            )
        else:
            st.warning(
                f"**LLM Suggestion Flagged Invalid:** {suggestion.get('validation_error', 'Unknown error')}\n\n"
                f"Raw output: `{suggestion.get('raw_output', '')}`"
            )

    # Never auto-accept or pre-fill from LLM suggestion; only pre-fill if already human-labeled
    default_sent_idx = (
        SENTIMENTS.index(str(existing["sentiment"]))
        if existing and str(existing["sentiment"]) in SENTIMENTS
        else None
    )
    widget_prefix = "train" if is_train else "test"
    sentiment = st.radio(
        "Sentiment (required, single choice):",
        options=SENTIMENTS,
        index=default_sent_idx,
        horizontal=True,
        key=f"{widget_prefix}_sentiment_{review_id}",
    )

    st.write("Complaint Topics (optional, multiple allowed — leave unchecked if no complaint):")
    existing_topics = set(existing["topics"]) if existing else set()
    cols = st.columns(3)
    selected_topics: list[str] = []
    for i, topic in enumerate(TOPICS):
        with cols[i % 3]:
            checked = st.checkbox(
                topic,
                value=(topic in existing_topics),
                key=f"{widget_prefix}_topic_{review_id}_{topic}",
            )
            if checked:
                selected_topics.append(topic)

    def _record_and_advance(final_sent: str, final_topics: list[str]) -> None:
        entry: dict[str, Any] = {
            "review_id": review_id,
            "comment": comment,
            "sentiment": final_sent,
            "topics": final_topics,
            "labeled_at": datetime.now(timezone.utc).isoformat(),
        }
        if is_train:
            sug_sent = suggestion["suggested_sentiment"] if has_valid_suggestion and suggestion else ""
            sug_topics = suggestion["suggested_topics"] if has_valid_suggestion and suggestion else []
            changed_sent = bool(has_valid_suggestion and final_sent != sug_sent)
            changed_top = bool(has_valid_suggestion and set(final_topics) != set(sug_topics))
            entry.update(
                {
                    "suggested_sentiment": sug_sent,
                    "suggested_topics": sug_topics,
                    "suggestion_valid": has_valid_suggestion,
                    "changed_sentiment": changed_sent,
                    "changed_topics": changed_top,
                    "changed": changed_sent or changed_top,
                }
            )
        saved[review_id] = entry
        save_labels(reviews_df, saved, labels_path, is_train=is_train)

        next_unlabeled = first_unlabeled_index(reviews_df, saved)
        if len(saved) < total:
            st.session_state[idx_key] = next_unlabeled
        elif idx + 1 < total:
            st.session_state[idx_key] = idx + 1
        st.rerun()

    st.divider()
    if is_train:
        if st.button(
            "✓ Accept Suggestion & Save →",
            disabled=(not has_valid_suggestion),
            use_container_width=True,
        ):
            assert suggestion is not None
            _record_and_advance(
                str(suggestion["suggested_sentiment"]),
                list(suggestion["suggested_topics"]),
            )

    nav_col1, nav_col2, nav_col3, nav_col4 = st.columns([1, 1.5, 1.5, 1])

    with nav_col1:
        if st.button("← Previous", disabled=(idx == 0), use_container_width=True):
            st.session_state[idx_key] = idx - 1
            st.rerun()

    with nav_col2:
        if st.button("Save & Next →", type="primary", use_container_width=True):
            if sentiment is None:
                st.warning("Please select a sentiment (`positive`, `neutral`, or `negative`) before saving.")
            else:
                _record_and_advance(sentiment, selected_topics)

    with nav_col3:
        if st.button("Next Unlabeled", disabled=(labeled_count == total), use_container_width=True):
            st.session_state[idx_key] = first_unlabeled_index(reviews_df, saved)
            st.rerun()

    with nav_col4:
        if st.button("Skip →", disabled=(idx >= total - 1), use_container_width=True):
            st.session_state[idx_key] = idx + 1
            st.rerun()

    with st.expander("Labeling Rules Quick Reference (from docs/labeling_rules.md)"):
        st.markdown(
            "- **Sentiment:** `positive` (satisfaction/praise), `neutral` (factual/balanced), "
            "`negative` (complaint/dissatisfaction/sarcasm).\n"
            "- **Topics:** Tag only complained/issue aspects (`product quality`, `shipping`, "
            "`packaging`, `price`, `service`, `other`). Leave empty for purely positive reviews."
        )


if __name__ == "__main__":
    main()
