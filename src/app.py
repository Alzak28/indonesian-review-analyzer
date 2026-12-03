"""Day 6 Streamlit App: Indonesian Review Analyzer (F1 to F5)."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clean_and_split import anonymize_text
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
    PredictionError,
    predict,
    validate_review_text,
)

st.set_page_config(
    page_title="Indonesian Review Analyzer",
    page_icon="📊",
    layout="wide",
)

DEMO_MAX_CSV_ROWS = 50
MAX_SESSION_API_CALLS = 60


def _init_session_state() -> None:
    if "prediction_cache" not in st.session_state:
        st.session_state["prediction_cache"] = {}
    if "dashboard_records" not in st.session_state:
        st.session_state["dashboard_records"] = []
    if "last_bad_rows" not in st.session_state:
        st.session_state["last_bad_rows"] = []
    if "last_batch_summary" not in st.session_state:
        st.session_state["last_batch_summary"] = None
    if "session_api_calls" not in st.session_state:
        st.session_state["session_api_calls"] = 0


def _predict_with_session_cache(raw_text: str) -> tuple[dict[str, Any], bool]:
    """Validate, anonymize, and predict a single review using session cache."""
    cleaned = validate_review_text(raw_text)
    anonymized = anonymize_text(cleaned)
    if not anonymized.strip():
        raise ValueError("Review text cannot be empty after removing personal info.")

    cache: dict[str, dict[str, Any]] = st.session_state["prediction_cache"]
    if anonymized in cache:
        return cache[anonymized], True

    used = int(st.session_state.get("session_api_calls", 0))
    if used >= MAX_SESSION_API_CALLS:
        raise PredictionError(
            f"Session request limit reached ({MAX_SESSION_API_CALLS}/{MAX_SESSION_API_CALLS} "
            "LLM requests used in this session). Refresh the page to start a new session."
        )

    result = predict(anonymized)
    cache[anonymized] = result
    st.session_state["session_api_calls"] = used + 1
    return result, False


def _render_single_review_tab() -> None:
    st.subheader("F1: Analyze One Review")
    st.caption(
        "Enter an Indonesian (or mixed English) e-commerce review. "
        "Personal info (names, phones, emails, addresses) is anonymized before analysis."
    )

    review_input = st.text_area(
        "Review text",
        placeholder="Contoh: Barang sampai cepat, tapi packaging penyok dan agak mahal.",
        height=130,
        max_chars=MAX_REVIEW_CHARS + 200,
    )

    if st.button("Analyze Review", type="primary"):
        try:
            result, from_cache = _predict_with_session_cache(review_input)
        except ValueError as exc:
            st.warning(str(exc))
            return
        except PredictionError as exc:
            st.error(str(exc))
            return

        col1, col2, col3 = st.columns(3)
        col1.metric("Sentiment", result["sentiment"].capitalize())
        topics_display = ", ".join(result["topics"]) if result["topics"] else "None"
        col2.metric("Topics", topics_display)
        col3.metric("Confidence", f"{result['confidence']:.0%}")

        st.caption(
            f"Anonymized text: `{result['anonymized_text']}`"
            + (" (from session cache)" if from_cache else "")
        )


def _render_csv_upload_tab() -> None:
    st.subheader("F2: Upload a CSV of Reviews")
    st.caption(
        f"Demo limits: up to {DEMO_MAX_CSV_ROWS} rows per CSV upload and "
        f"{MAX_SESSION_API_CALLS} LLM requests per session (cached duplicates are free). "
        "Uploaded data is anonymized and kept in memory only for this session."
    )

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded is None:
        return

    try:
        df = read_uploaded_csv(uploaded)
    except ValueError as exc:
        st.error(str(exc))
        return

    columns = [str(c) for c in df.columns]
    if not columns:
        st.error("The uploaded CSV has no columns.")
        return

    detected = detect_review_column(columns)
    default_idx = columns.index(detected) if detected in columns else 0
    if detected is None:
        st.info(
            "Could not auto-detect a standard review column (e.g. `comment`, `review`, `text`). "
            "Please select the review text column below."
        )

    selected_col = st.selectbox(
        "Select review text column",
        options=columns,
        index=default_idx,
    )

    if st.button("Process CSV", type="primary"):
        try:
            prepared = prepare_csv_rows(df, selected_col, max_rows=DEMO_MAX_CSV_ROWS)
        except ValueError as exc:
            st.error(str(exc))
            return

        if prepared.truncated_count > 0:
            st.warning(
                f"CSV has {prepared.total_input_rows} rows. "
                f"To protect the demo API quota, only the first {DEMO_MAX_CSV_ROWS} rows "
                f"will be processed ({prepared.truncated_count} rows skipped)."
            )

        st.session_state["last_bad_rows"] = prepared.bad_rows
        if not prepared.valid_rows:
            st.warning("No valid non-empty rows found to process.")
            st.session_state["dashboard_records"] = []
            return

        remaining_calls = max(
            0, MAX_SESSION_API_CALLS - int(st.session_state.get("session_api_calls", 0))
        )

        progress_bar = st.progress(0.0, text="Starting classification...")

        def _on_progress(done: int, count: int) -> None:
            pct = done / count if count else 1.0
            progress_bar.progress(pct, text=f"Processed {done}/{count} reviews...")

        batch = process_reviews_batch(
            prepared.valid_rows,
            cache=st.session_state["prediction_cache"],
            predict_fn=predict,
            progress_callback=_on_progress,
            max_api_calls=remaining_calls,
        )
        progress_bar.empty()
        st.session_state["session_api_calls"] = (
            int(st.session_state.get("session_api_calls", 0)) + batch.api_calls
        )

        if batch.fatal_error:
            st.error(batch.fatal_error)
            return

        st.session_state["dashboard_records"] = batch.records
        st.session_state["last_batch_summary"] = {
            "processed": len(batch.records),
            "bad_rows": len(prepared.bad_rows),
            "failed_api": len(batch.failed_rows),
            "cache_hits": batch.cache_hits,
            "api_calls": batch.api_calls,
        }

        if batch.limit_reached:
            st.warning(
                f"Session request limit reached ({MAX_SESSION_API_CALLS}/{MAX_SESSION_API_CALLS} "
                "LLM requests used in this session). Remaining uncached rows were skipped. "
                "Refresh the page to start a new session."
            )

        if batch.failed_rows:
            st.warning(
                f"{len(batch.failed_rows)} rows failed during API classification "
                "and were skipped."
            )

    summary = st.session_state.get("last_batch_summary")
    if summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Analyzed Reviews", summary["processed"])
        c2.metric("Bad / Empty Rows", summary["bad_rows"])
        c3.metric("API Calls", summary["api_calls"])
        c4.metric("Cache Hits", summary["cache_hits"])

    bad_rows = st.session_state.get("last_bad_rows") or []
    if bad_rows:
        with st.expander(f"View {len(bad_rows)} bad or empty rows"):
            st.dataframe(pd.DataFrame(bad_rows), use_container_width=True, hide_index=True)


def _render_dashboard_tab() -> None:
    st.subheader("F5: Top Complaints Dashboard")
    records: list[dict[str, Any]] = st.session_state.get("dashboard_records") or []

    if not records:
        st.info("Upload and process a CSV in the **Upload CSV** tab to view the dashboard.")
        return

    if st.button("Clear Session Results"):
        st.session_state["dashboard_records"] = []
        st.session_state["last_bad_rows"] = []
        st.session_state["last_batch_summary"] = None
        st.rerun()

    # Bar chart of top complaint topics (negative reviews)
    st.markdown("#### Top Complaint Topics (Negative Reviews)")
    neg_records = [r for r in records if r["sentiment"] == "negative"]
    topic_counts: Counter[str] = Counter()
    for r in neg_records:
        for topic in r["topics"]:
            topic_counts[topic] += 1

    if topic_counts:
        chart_df = pd.DataFrame(
            [
                {"Topic": topic, "Negative Reviews": count}
                for topic, count in topic_counts.most_common()
            ]
        ).set_index("Topic")
        st.bar_chart(chart_df)
    else:
        st.info("No complaint topics found in negative reviews for this batch.")

    # Filters by sentiment and topic
    st.markdown("#### Filter Source Reviews")
    f_col1, f_col2 = st.columns(2)
    selected_sentiments = f_col1.multiselect(
        "Filter by sentiment",
        options=list(VALID_SENTIMENTS),
        default=list(VALID_SENTIMENTS),
    )
    topic_options = list(VALID_TOPICS) + ["(no topic)"]
    selected_topics = f_col2.multiselect(
        "Filter by topic",
        options=topic_options,
        default=topic_options,
    )

    filtered: list[dict[str, Any]] = []
    selected_topic_set = set(selected_topics)
    for r in records:
        if r["sentiment"] not in selected_sentiments:
            continue
        row_topics = r["topics"]
        if not row_topics:
            topic_match = "(no topic)" in selected_topic_set
        else:
            topic_match = any(t in selected_topic_set for t in row_topics)
        if topic_match:
            filtered.append(
                {
                    "Row": r["row_number"],
                    "Review (Anonymized)": r["review_text"],
                    "Sentiment": r["sentiment"],
                    "Topics": ", ".join(row_topics) if row_topics else "(none)",
                    "Confidence": f"{r['confidence']:.0%}",
                }
            )

    st.caption(f"Showing {len(filtered)} of {len(records)} analyzed reviews.")
    st.dataframe(pd.DataFrame(filtered), use_container_width=True, hide_index=True)


def main() -> None:
    _init_session_state()
    used_calls = int(st.session_state.get("session_api_calls", 0))
    st.title("Indonesian Review Analyzer")
    st.caption(
        f"Model: Gemini Few-Shot LLM (`gemini-3.5-flash-lite`) | "
        f"Session requests: {used_calls}/{MAX_SESSION_API_CALLS}"
    )

    tab_single, tab_csv, tab_dash = st.tabs(
        ["Analyze One Review (F1)", "Upload CSV (F2)", "Complaints Dashboard (F5)"]
    )
    with tab_single:
        _render_single_review_tab()
    with tab_csv:
        _render_csv_upload_tab()
    with tab_dash:
        _render_dashboard_tab()


if __name__ == "__main__":
    main()
