from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from bertopic import BERTopic
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.golden_eval import (
    compute_golden_eval_nmi,
)


def _validate_embeddings_and_topics(
    embeddings: np.ndarray,
    topics: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Convert and validate embeddings (2D) and topics (1D, matching length)."""
    embeddings_arr = np.asarray(embeddings, dtype=float)
    topics_arr = np.asarray(topics)

    if embeddings_arr.size == 0 or topics_arr.size == 0:
        return embeddings_arr, topics_arr
    if embeddings_arr.ndim != 2:
        raise ValueError(
            f"embeddings must be a 2D array, got shape {embeddings_arr.shape}"
        )
    if len(embeddings_arr) != len(topics_arr):
        raise ValueError(
            f"embeddings length ({len(embeddings_arr)}) must match topics length ({len(topics_arr)})"
        )
    return embeddings_arr, topics_arr


def _filter_non_outlier_embeddings_and_topics(
    embeddings: np.ndarray,
    topics: Sequence[int],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate embeddings/topics and drop ``-1`` outliers, returning ``None`` if empty."""
    embeddings_arr, topics_arr = _validate_embeddings_and_topics(embeddings, topics)
    if embeddings_arr.size == 0 or topics_arr.size == 0:
        return None

    non_outlier_mask = topics_arr != -1
    filtered_embeddings = embeddings_arr[non_outlier_mask]
    filtered_topics = topics_arr[non_outlier_mask]
    if filtered_topics.size == 0:
        return None
    return filtered_embeddings, filtered_topics


def compute_cosine_silhouette_score(
    embeddings: np.ndarray,
    topics: Sequence[int],
) -> float | None:
    """Compute cosine Silhouette Score on original embeddings, excluding ``-1`` outliers.

    Returns ``None`` when fewer than 2 non-outlier topics exist or when every
    non-outlier document is in its own singleton topic.
    """
    filtered = _filter_non_outlier_embeddings_and_topics(embeddings, topics)
    if filtered is None:
        return None
    filtered_embeddings, filtered_topics = filtered

    n_samples = len(filtered_topics)
    n_unique_topics = len(np.unique(filtered_topics))
    if n_unique_topics < 2 or n_unique_topics >= n_samples:
        return None

    return float(
        silhouette_score(filtered_embeddings, filtered_topics, metric="cosine")
    )


def compute_inter_topic_centroid_similarity(
    embeddings: np.ndarray,
    topics: Sequence[int],
) -> dict[str, float] | None:
    """Compute pairwise cosine similarity between non-outlier topic centroids.

    Each topic centroid is the mean embedding of all documents assigned to that
    topic (excluding ``-1`` outliers). Returns ``mean``, ``p95``, and ``max``
    pairwise similarities across all unique topic pairs, or ``None`` when fewer
    than 2 non-outlier topics exist.
    """
    filtered = _filter_non_outlier_embeddings_and_topics(embeddings, topics)
    if filtered is None:
        return None
    filtered_embeddings, filtered_topics = filtered

    unique_topics = np.unique(filtered_topics)
    if len(unique_topics) < 2:
        return None

    centroids = np.vstack(
        [
            filtered_embeddings[filtered_topics == topic_id].mean(axis=0)
            for topic_id in unique_topics
        ]
    )
    sim_matrix = np.clip(cosine_similarity(centroids), -1.0, 1.0)
    upper_indices = np.triu_indices(len(centroids), k=1)
    pairwise_sims = sim_matrix[upper_indices]

    return {
        "mean_inter_topic_centroid_similarity": float(np.mean(pairwise_sims)),
        "p95_inter_topic_centroid_similarity": float(np.percentile(pairwise_sims, 95)),
        "max_inter_topic_centroid_similarity": float(np.max(pairwise_sims)),
    }


def compute_bertopic_metrics(
    topic_model: BERTopic,
    topics: Sequence[int],
    probabilities: np.ndarray | None = None,
    fit_duration_seconds: float | None = None,
    embeddings: np.ndarray | None = None,
    docs: Sequence[str] | None = None,
    golden_eval_df: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Compute core topic count, outlier, size distribution, diversity, and cluster quality metrics."""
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

    if embeddings is not None:
        cosine_silhouette = compute_cosine_silhouette_score(embeddings, topics)
        if cosine_silhouette is not None:
            metrics["cosine_silhouette_score"] = cosine_silhouette
        centroid_similarity = compute_inter_topic_centroid_similarity(
            embeddings, topics
        )
        if centroid_similarity is not None:
            metrics.update(centroid_similarity)

    if docs is not None and golden_eval_df is not None:
        golden_nmi = compute_golden_eval_nmi(docs, topics, golden_eval_df)
        if golden_nmi is not None:
            metrics["golden_eval_nmi"] = golden_nmi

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
