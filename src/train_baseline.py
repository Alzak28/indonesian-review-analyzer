"""Day 4 TF-IDF + Logistic Regression baseline training and evaluation script.

Trains:
  1. A 3-class LogisticRegression sentiment model (positive, neutral, negative).
  2. A multi-label OneVsRestClassifier(LogisticRegression) topic model.

Strict anti-leakage rules:
  - Test reviews (100 rows) are never used for training, TF-IDF fitting, or tuning.
  - Any training or public rows that are exact or near-duplicates (sim >= 0.85)
    of any test review are excluded from training.
  - TF-IDF vectorizers are fit inside each CV fold via sklearn Pipeline.
  - Hyperparameters and data regime (human-only vs human + clean public sentiment)
    are selected strictly by 5-fold CV on the human-labeled training set.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

from src.check_data import (
    CLEANED_PATH,
    TEST_LABELS_PATH,
    TRAIN_LABELS_PATH,
    VALID_SENTIMENTS,
    VALID_TOPICS,
    find_near_duplicates,
    normalize_text,
    parse_topics,
)
from src.evaluate import evaluate_predictions, print_report

SEED = 42
NEAR_DUP_THRESHOLD = 0.85


def build_vectorizer(
    feature_type: str,
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> TfidfVectorizer | FeatureUnion:
    """Build a word, char_wb, or combined word+char_wb TF-IDF vectorizer."""
    if feature_type == "word":
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=min_df,
            max_features=20000,
            sublinear_tf=sublinear_tf,
        )
    if feature_type == "char":
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=min_df,
            max_features=30000,
            sublinear_tf=sublinear_tf,
        )
    if feature_type == "combined":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        min_df=min_df,
                        max_features=20000,
                        sublinear_tf=sublinear_tf,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=min_df,
                        max_features=30000,
                        sublinear_tf=sublinear_tf,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown feature_type: {feature_type}")


def build_sentiment_pipeline(
    feature_type: str,
    c_val: float,
    class_weight: str | None,
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> Pipeline:
    """Create a TF-IDF + 3-class LogisticRegression pipeline."""
    return Pipeline(
        [
            ("tfidf", build_vectorizer(feature_type, min_df=min_df, sublinear_tf=sublinear_tf)),
            (
                "clf",
                LogisticRegression(
                    C=c_val,
                    class_weight=class_weight,
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def build_topic_pipeline(
    feature_type: str,
    c_val: float,
    class_weight: str | None,
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> Pipeline:
    """Create a TF-IDF + OneVsRest LogisticRegression multi-label pipeline."""
    return Pipeline(
        [
            ("tfidf", build_vectorizer(feature_type, min_df=min_df, sublinear_tf=sublinear_tf)),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(
                        C=c_val,
                        class_weight=class_weight,
                        max_iter=1000,
                        random_state=SEED,
                    )
                ),
            ),
        ]
    )


def load_clean_datasets(
    train_path: Path,
    test_path: Path,
    cleaned_path: Path,
    threshold: float = NEAR_DUP_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Load train, test, and leak-free extra public sentiment rows."""
    train_df = pd.read_csv(train_path, encoding="utf-8")
    test_df = pd.read_csv(test_path, encoding="utf-8")

    test_texts = test_df["comment"].astype(str).tolist()
    train_texts = train_df["comment"].astype(str).tolist()

    # Remove any train rows that are near-duplicates of test rows
    train_test_dups = find_near_duplicates(train_texts, test_texts, threshold=threshold)
    drop_train_indices = sorted({src_idx for src_idx, _, _ in train_test_dups})
    dropped_train_ids = train_df.iloc[drop_train_indices]["review_id"].tolist()
    clean_train_df = train_df.drop(index=drop_train_indices).reset_index(drop=True)

    # Load extra public sentiment rows, excluding test, train, and near-dups of test
    extra_df = pd.DataFrame(columns=["review_id", "comment", "sentiment"])
    if cleaned_path.exists():
        cleaned_df = pd.read_csv(cleaned_path, encoding="utf-8")
        valid_public = cleaned_df[
            cleaned_df["sentiment"].astype(str).str.strip().isin(VALID_SENTIMENTS)
        ].copy()

        excluded_ids = set(test_df["review_id"].astype(str)) | set(train_df["review_id"].astype(str))
        excluded_texts = {normalize_text(t) for t in test_texts} | {
            normalize_text(t) for t in train_texts
        }
        mask = (~valid_public["review_id"].astype(str).isin(excluded_ids)) & (
            ~valid_public["comment"].map(normalize_text).isin(excluded_texts)
        )
        candidate_extra = valid_public.loc[mask, ["review_id", "comment", "sentiment"]].reset_index(
            drop=True
        )
        extra_test_dups = find_near_duplicates(
            candidate_extra["comment"].astype(str).tolist(),
            test_texts,
            threshold=threshold,
        )
        drop_extra_indices = sorted({src_idx for src_idx, _, _ in extra_test_dups})
        extra_df = candidate_extra.drop(index=drop_extra_indices).reset_index(drop=True)

    info = {
        "raw_train_count": len(train_df),
        "dropped_train_near_dup_ids": dropped_train_ids,
        "clean_train_count": len(clean_train_df),
        "test_count": len(test_df),
        "clean_extra_sentiment_count": len(extra_df),
    }
    return clean_train_df, test_df, extra_df, info


def select_sentiment_config(
    train_df: pd.DataFrame,
    extra_df: pd.DataFrame,
    use_extra_public: bool,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Select best sentiment pipeline via 5-fold Stratified CV on training data."""
    x_human = train_df["comment"].astype(str).to_numpy()
    y_human = train_df["sentiment"].astype(str).str.strip().to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(skf.split(x_human, y_human))

    regimes = ["human_only"]
    if use_extra_public and len(extra_df) > 0:
        regimes.append("human_plus_public")

    x_extra = extra_df["comment"].astype(str).to_numpy()
    y_extra = extra_df["sentiment"].astype(str).str.strip().to_numpy()

    candidates: list[dict[str, object]] = []
    for regime in regimes:
        for feature_type in ("word", "char", "combined"):
            for c_val in (0.5, 1.0, 2.0, 5.0):
                for class_weight in (None, "balanced"):
                    fold_scores: list[float] = []
                    for train_idx, val_idx in folds:
                        x_tr = x_human[train_idx]
                        y_tr = y_human[train_idx]
                        if regime == "human_plus_public":
                            x_tr = np.concatenate([x_tr, x_extra])
                            y_tr = np.concatenate([y_tr, y_extra])

                        pipe = build_sentiment_pipeline(
                            feature_type=feature_type,
                            c_val=c_val,
                            class_weight=class_weight,
                            min_df=2,
                            sublinear_tf=True,
                        )
                        pipe.fit(x_tr, y_tr)
                        preds = pipe.predict(x_human[val_idx])
                        score = float(
                            f1_score(
                                y_human[val_idx],
                                preds,
                                labels=list(VALID_SENTIMENTS),
                                average="macro",
                                zero_division=0,
                            )
                        )
                        fold_scores.append(score)

                    candidates.append(
                        {
                            "regime": regime,
                            "feature_type": feature_type,
                            "C": c_val,
                            "class_weight": class_weight,
                            "min_df": 2,
                            "sublinear_tf": True,
                            "cv_macro_f1_mean": round(float(np.mean(fold_scores)), 4),
                            "cv_macro_f1_std": round(float(np.std(fold_scores)), 4),
                        }
                    )

    candidates.sort(key=lambda r: r["cv_macro_f1_mean"], reverse=True)
    return candidates[0], candidates


def select_topic_config(
    train_df: pd.DataFrame,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Select best multi-label topic pipeline via 5-fold CV on training data."""
    x_human = train_df["comment"].astype(str).to_numpy()
    topic_lists = [parse_topics(v) for v in train_df["topics"]]
    mlb = MultiLabelBinarizer(classes=list(VALID_TOPICS))
    y_topics = mlb.fit_transform(topic_lists)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(kf.split(x_human))

    candidates: list[dict[str, object]] = []
    for feature_type in ("word", "char", "combined"):
        for c_val in (0.5, 1.0, 2.0, 5.0):
            for class_weight in (None, "balanced"):
                fold_scores: list[float] = []
                for train_idx, val_idx in folds:
                    pipe = build_topic_pipeline(
                        feature_type=feature_type,
                        c_val=c_val,
                        class_weight=class_weight,
                        min_df=2,
                        sublinear_tf=True,
                    )
                    pipe.fit(x_human[train_idx], y_topics[train_idx])
                    preds = pipe.predict(x_human[val_idx])
                    score = float(
                        f1_score(
                            y_topics[val_idx],
                            preds,
                            average="micro",
                            zero_division=0,
                        )
                    )
                    fold_scores.append(score)

                candidates.append(
                    {
                        "feature_type": feature_type,
                        "C": c_val,
                        "class_weight": class_weight,
                        "min_df": 2,
                        "sublinear_tf": True,
                        "cv_micro_f1_mean": round(float(np.mean(fold_scores)), 4),
                        "cv_micro_f1_std": round(float(np.std(fold_scores)), 4),
                    }
                )

    candidates.sort(key=lambda r: r["cv_micro_f1_mean"], reverse=True)
    return candidates[0], candidates


def main() -> int:
    parser = argparse.ArgumentParser(description="Train TF-IDF + LogisticRegression baseline.")
    parser.add_argument("--train", type=Path, default=TRAIN_LABELS_PATH)
    parser.add_argument("--test", type=Path, default=TEST_LABELS_PATH)
    parser.add_argument("--cleaned", type=Path, default=CLEANED_PATH)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--no-extra-public",
        action="store_true",
        help="Disable extra public sentiment rows and use only human-labeled train rows.",
    )
    args = parser.parse_args()

    clean_train_df, test_df, extra_df, data_info = load_clean_datasets(
        args.train,
        args.test,
        args.cleaned,
    )
    print("=== Training Data Summary ===")
    print(json.dumps(data_info, indent=2))

    # 1. CV tuning on training data only
    print("\nRunning 5-fold CV for Sentiment...")
    best_sent_cfg, sent_cv_all = select_sentiment_config(
        clean_train_df,
        extra_df,
        use_extra_public=not args.no_extra_public,
    )
    print("Best Sentiment CV config:", best_sent_cfg)

    print("\nRunning 5-fold CV for Topics...")
    best_topic_cfg, topic_cv_all = select_topic_config(clean_train_df)
    print("Best Topic CV config:", best_topic_cfg)

    # 2. Fit final models on full training set
    x_train_sent = clean_train_df["comment"].astype(str).to_numpy()
    y_train_sent = clean_train_df["sentiment"].astype(str).str.strip().to_numpy()
    if best_sent_cfg["regime"] == "human_plus_public":
        x_train_sent = np.concatenate([x_train_sent, extra_df["comment"].astype(str).to_numpy()])
        y_train_sent = np.concatenate(
            [y_train_sent, extra_df["sentiment"].astype(str).str.strip().to_numpy()]
        )

    final_sent_model = build_sentiment_pipeline(
        feature_type=str(best_sent_cfg["feature_type"]),
        c_val=float(best_sent_cfg["C"]),
        class_weight=best_sent_cfg["class_weight"],  # type: ignore[arg-type]
        min_df=int(best_sent_cfg["min_df"]),
        sublinear_tf=bool(best_sent_cfg["sublinear_tf"]),
    )
    final_sent_model.fit(x_train_sent, y_train_sent)

    mlb = MultiLabelBinarizer(classes=list(VALID_TOPICS))
    y_train_topics = mlb.fit_transform([parse_topics(v) for v in clean_train_df["topics"]])
    final_topic_model = build_topic_pipeline(
        feature_type=str(best_topic_cfg["feature_type"]),
        c_val=float(best_topic_cfg["C"]),
        class_weight=best_topic_cfg["class_weight"],  # type: ignore[arg-type]
        min_df=int(best_topic_cfg["min_df"]),
        sublinear_tf=bool(best_topic_cfg["sublinear_tf"]),
    )
    final_topic_model.fit(clean_train_df["comment"].astype(str).to_numpy(), y_train_topics)

    # 3. Save models and config
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_sent_model, args.models_dir / "baseline_sentiment.joblib")
    joblib.dump(final_topic_model, args.models_dir / "baseline_topics.joblib")
    joblib.dump(mlb, args.models_dir / "topic_binarizer.joblib")

    config_payload = {
        "seed": SEED,
        "near_dup_threshold": NEAR_DUP_THRESHOLD,
        "data_info": data_info,
        "best_sentiment_config": best_sent_cfg,
        "best_topic_config": best_topic_cfg,
        "top_5_sentiment_cv": sent_cv_all[:5],
        "top_5_topic_cv": topic_cv_all[:5],
    }
    (args.models_dir / "baseline_config.json").write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )

    # 4. Run ONCE on test set (measure per-review inference latency)
    test_comments = test_df["comment"].astype(str).tolist()
    pred_rows = []
    for idx, text in enumerate(test_comments):
        t0 = time.perf_counter()
        pred_s = str(final_sent_model.predict([text])[0])
        pred_t_vec = final_topic_model.predict([text])
        pred_t = list(mlb.inverse_transform(pred_t_vec)[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        pred_rows.append(
            {
                "review_id": test_df.iloc[idx]["review_id"],
                "pred_sentiment": pred_s,
                "pred_topics": json.dumps(pred_t),
                "latency_ms": round(elapsed_ms, 4),
            }
        )

    pred_df = pd.DataFrame(pred_rows)
    pred_path = args.results_dir / "baseline_test_predictions.csv"
    pred_df.to_csv(pred_path, index=False, encoding="utf-8")

    # 5. Evaluate using model-agnostic evaluator
    metrics, wrong_df = evaluate_predictions(test_df, pred_df)
    print("\n=== FINAL TEST SET RESULTS (RUN ONCE) ===")
    print_report(metrics)

    wrong_path = args.results_dir / "baseline_wrong_predictions.csv"
    wrong_df.to_csv(wrong_path, index=False, encoding="utf-8")

    metrics_path = args.results_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSaved models to: {args.models_dir}/")
    print(f"Saved test predictions to: {pred_path}")
    print(f"Saved wrong predictions to: {wrong_path}")
    print(f"Saved metrics JSON to: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
