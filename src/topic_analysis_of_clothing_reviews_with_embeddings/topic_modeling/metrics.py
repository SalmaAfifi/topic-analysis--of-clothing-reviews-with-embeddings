from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from bertopic import BERTopic


def compute_bertopic_metrics(
    topic_model: BERTopic,
    topics: Sequence[int],
    probabilities: np.ndarray | None = None,
    fit_duration_seconds: float | None = None,
) -> dict[str, float]:
    """Compute core topic count, outlier, size distribution, and diversity metrics."""
    topics_arr = np.asarray(topics)
    num_docs = len(topics_arr)
    num_outliers = int(np.sum(topics_arr == -1)) if num_docs else 0

    topic_info = topic_model.get_topic_info()
    non_outliers = topic_info[topic_info["Topic"] != -1]
    num_topics = len(non_outliers)

    metrics: dict[str, float] = {
        "num_documents": float(num_docs),
        "num_topics": float(num_topics),
        "num_outliers": float(num_outliers),
        "outlier_ratio": float(num_outliers / num_docs) if num_docs else 0.0,
        "topic_diversity": 0.0,
    }

    if num_topics > 0:
        counts = non_outliers["Count"].to_numpy(dtype=float)
        metrics.update(
            {
                "largest_topic_size": float(counts.max()),
                "smallest_topic_size": float(counts.min()),
                "mean_topic_size": float(counts.mean()),
                "median_topic_size": float(np.median(counts)),
            }
        )
        top_words = [
            word
            for topic_id, words in topic_model.get_topics().items()
            if topic_id != -1 and words
            for word, _ in words
            if word
        ]
        if top_words:
            metrics["topic_diversity"] = float(len(set(top_words)) / len(top_words))

    if probabilities is not None:
        probs = np.asarray(probabilities, dtype=float)
        if probs.size > 0:
            max_probs = np.nanmax(probs, axis=1) if probs.ndim == 2 else probs
            valid = max_probs[~np.isnan(max_probs)]
            if valid.size > 0:
                metrics["mean_topic_probability"] = float(valid.mean())

    if fit_duration_seconds is not None:
        metrics["fit_duration_seconds"] = float(fit_duration_seconds)

    return metrics
