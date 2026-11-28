from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sklearn.metrics import normalized_mutual_info_score

GOLDEN_ASPECTS: tuple[str, ...] = (
    "Fit/Sizing",
    "Fabric/Material",
    "Color/Pattern",
    "Quality/Defects",
    "Price/Value",
    "Comfort",
    "Styling/Versatility",
    "Petite/Length",
    "Generic Praise",
)


def load_golden_eval_set(
    path: str | Path,
    *,
    validate_aspects: bool = True,
) -> pd.DataFrame:
    """Load and validate a hand-labeled golden evaluation CSV (`sentence`, `aspect`)."""
    csv_path = Path(path)
    df = pd.read_csv(csv_path)

    required_cols = {"sentence", "aspect"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Golden eval set at {csv_path} is missing required columns: {sorted(missing_cols)}"
        )

    cleaned = df.dropna(subset=["sentence", "aspect"]).copy()
    cleaned["sentence"] = cleaned["sentence"].astype(str)
    cleaned["aspect"] = cleaned["aspect"].astype(str)

    if validate_aspects:
        unknown = sorted(set(cleaned["aspect"]) - set(GOLDEN_ASPECTS))
        if unknown:
            raise ValueError(
                f"Golden eval set contains unknown aspect labels: {unknown}. "
                f"Expected subset of {list(GOLDEN_ASPECTS)}."
            )

    return cleaned.reset_index(drop=True)


def compute_golden_eval_nmi(
    docs: Sequence[str],
    topics: Sequence[int],
    golden_df: pd.DataFrame,
    *,
    exclude_outliers: bool = True,
) -> float | None:
    """Compute Normalized Mutual Information (0-1) between predicted topics and golden aspects.

    Matches golden sentences verbatim against ``docs`` and returns ``None`` when
    fewer than 2 evaluated samples remain (after optional ``-1`` outlier filtering).
    """
    if len(docs) != len(topics):
        raise ValueError(
            f"docs length ({len(docs)}) must match topics length ({len(topics)})"
        )

    required_cols = {"sentence", "aspect"}
    missing_cols = required_cols - set(golden_df.columns)
    if missing_cols:
        raise ValueError(
            f"golden_df is missing required columns: {sorted(missing_cols)}"
        )

    doc_to_topic: dict[str, int] = {}
    for doc, topic in zip(docs, topics):
        doc_str = str(doc)
        if doc_str not in doc_to_topic:
            doc_to_topic[doc_str] = int(topic)

    matched_true: list[str] = []
    matched_pred: list[int] = []
    for sentence, aspect in zip(golden_df["sentence"], golden_df["aspect"]):
        if pd.isna(sentence) or pd.isna(aspect):
            continue
        sentence_str = str(sentence)
        if sentence_str in doc_to_topic:
            matched_true.append(str(aspect))
            matched_pred.append(doc_to_topic[sentence_str])

    if not matched_true:
        return None

    true_arr = np.asarray(matched_true)
    pred_arr = np.asarray(matched_pred, dtype=int)

    if exclude_outliers:
        non_outlier_mask = pred_arr != -1
        true_arr = true_arr[non_outlier_mask]
        pred_arr = pred_arr[non_outlier_mask]

    if len(pred_arr) < 2:
        return None

    return float(normalized_mutual_info_score(true_arr, pred_arr))


def evaluate_model_on_golden_set(
    topic_model: BERTopic,
    golden_df: pd.DataFrame,
    *,
    docs: Sequence[str] | None = None,
    topics: Sequence[int] | None = None,
    embeddings: np.ndarray | None = None,
    exclude_outliers: bool = True,
) -> float | None:
    """Evaluate a fitted BERTopic model on a golden eval set using NMI.

    When ``docs`` and ``topics`` are supplied (e.g., from a training run whose
    corpus includes the golden sentences), matches directly without re-running
    ``topic_model.transform()``. Otherwise transforms the golden sentences with
    the fitted model.
    """
    if docs is not None and topics is not None:
        return compute_golden_eval_nmi(
            docs,
            topics,
            golden_df,
            exclude_outliers=exclude_outliers,
        )

    golden_sentences = golden_df["sentence"].astype(str).tolist()
    predicted_topics, _ = topic_model.transform(
        golden_sentences, embeddings=embeddings
    )
    return compute_golden_eval_nmi(
        golden_sentences,
        predicted_topics,
        golden_df,
        exclude_outliers=exclude_outliers,
    )
