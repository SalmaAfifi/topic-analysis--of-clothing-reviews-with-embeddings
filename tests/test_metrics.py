from __future__ import annotations

import unittest

import numpy as np
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer

from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.metrics import (
    compute_bertopic_metrics,
)

SAMPLE_DOCS = [
    "great dress fits very well and comfortable soft fabric",
    "love the soft material and perfect fit on this dress",
    "super comfy fabric and flattering fit every time",
    "terrible quality fabric ripped after first gentle wash",
    "cheap material snags easily and fell apart after washing",
    "poor stitching and cheap fabric not worth the price",
    "runs small had to size up one size in the shoulders",
    "too tight around the waist definitely size up one",
    "sizing runs small especially through the bust and arms",
    "beautiful vibrant navy color looks gorgeous in person",
    "pretty bright emerald color even nicer than the photo",
    "lovely rich color and delicate floral print pattern",
] * 4


class _DeterministicEmbedder(BaseEmbedder):
    def __init__(self, embedding_model: str = "dummy-embedder") -> None:
        super().__init__()
        self.embedding_model = embedding_model

    def embed(self, documents: list[str], verbose: bool = False) -> np.ndarray:
        rng = np.random.default_rng(42)
        vectors = []
        for doc in documents:
            lowered = doc.lower()
            if "wash" in lowered or "cheap" in lowered or "ripped" in lowered:
                center = np.array([1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0])
            elif "size" in lowered or "tight" in lowered or "small" in lowered:
                center = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0])
            elif "color" in lowered or "print" in lowered or "navy" in lowered:
                center = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 0.0])
            else:
                center = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.2])
            noise = rng.normal(scale=0.05, size=center.shape)
            vectors.append((center + noise).astype(np.float32))
        return np.vstack(vectors)


def _make_lightweight_bertopic(n_clusters: int = 4) -> BERTopic:
    return BERTopic(
        embedding_model=_DeterministicEmbedder(),
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=KMeans(n_clusters=n_clusters, random_state=42, n_init="auto"),
        vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2)),
        ctfidf_model=ClassTfidfTransformer(
            bm25_weighting=True, reduce_frequent_words=True
        ),
        representation_model=KeyBERTInspired(),
    )


class TestBertopicMetrics(unittest.TestCase):
    def test_compute_bertopic_metrics_with_outliers_and_probabilities(self) -> None:
        tm = _make_lightweight_bertopic(n_clusters=4)
        topics, _ = tm.fit_transform(SAMPLE_DOCS)

        topics_with_outliers = [-1, -1] + list(topics[2:])
        probs_2d = np.full((len(SAMPLE_DOCS), 4), 0.1, dtype=float)
        probs_2d[:, 0] = 0.85

        metrics = compute_bertopic_metrics(
            topic_model=tm,
            topics=topics_with_outliers,
            probabilities=probs_2d,
            fit_duration_seconds=1.25,
        )

        self.assertEqual(metrics["num_documents"], float(len(SAMPLE_DOCS)))
        self.assertEqual(metrics["num_topics"], 4.0)
        self.assertEqual(metrics["num_outliers"], 2.0)
        self.assertAlmostEqual(
            metrics["outlier_ratio"], 2.0 / len(SAMPLE_DOCS), places=6
        )
        self.assertGreater(metrics["topic_diversity"], 0.0)
        self.assertLessEqual(metrics["topic_diversity"], 1.0)
        self.assertAlmostEqual(metrics["mean_topic_probability"], 0.85, places=6)
        self.assertAlmostEqual(metrics["fit_duration_seconds"], 1.25, places=6)


if __name__ == "__main__":
    unittest.main()
