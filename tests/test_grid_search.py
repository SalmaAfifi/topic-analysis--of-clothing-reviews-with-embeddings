from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling import (
    DEFAULT_RANDOM_STATE,
    bertopic_model as bertopic_model_module,
    build_bertopic_models,
    build_bertopic_param_grid,
    build_run_name,
    create_bertopic_model,
    load_or_compute_embeddings,
)

SAMPLE_DOCS = [
    "great dress fits very well and comfortable soft fabric",
    "love the soft material and perfect fit on this dress",
    "terrible quality fabric ripped after first gentle wash",
    "runs small had to size up one size in the shoulders",
]


class _CountingDeterministicEmbedder(BaseEmbedder):
    """Fast offline embedder that counts embed calls."""

    def __init__(self, embedding_model: str = "text-embedding-3-large") -> None:
        super().__init__()
        self.embedding_model = embedding_model
        self.embed_calls = 0

    def embed(self, documents: list[str], verbose: bool = False) -> np.ndarray:
        self.embed_calls += 1
        rng = np.random.default_rng(42)
        return rng.normal(size=(len(documents), 10)).astype(np.float32)


class TestBertopicGridSearch(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="test_bertopic_grid_")
        self.tmp_path = Path(self._tmp_dir.name)

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def test_param_grid_counts_and_ranges(self) -> None:
        grid = build_bertopic_param_grid()
        combos = list(grid)

        # UMAP: 2 (n_neighbors 10, 15) * 2 (n_components 7, 10) = 4
        # PCA: 2 (n_components 5, 8)
        # KMeans: 4 (n_clusters 5, 10, 20, 30)
        # HDBSCAN: 3 * 3 * 2 = 18
        # Total = (4 + 2) * (4 + 18) = 6 * 22 = 132
        self.assertEqual(len(combos), 132)

        umap_combos = [p for p in combos if p["dim_reduction_type"] == "umap"]
        pca_combos = [p for p in combos if p["dim_reduction_type"] == "pca"]
        kmeans_combos = [p for p in combos if p["cluster_type"] == "kmeans"]
        hdbscan_combos = [p for p in combos if p["cluster_type"] == "hdbscan"]

        self.assertEqual(len(umap_combos), 4 * 22)
        self.assertEqual(len(pca_combos), 2 * 22)
        self.assertEqual(len(kmeans_combos), 6 * 4)
        self.assertEqual(len(hdbscan_combos), 6 * 18)

        self.assertEqual({p["umap_n_neighbors"] for p in umap_combos}, {10, 15})
        self.assertEqual({p["umap_n_components"] for p in umap_combos}, {7, 10})
        self.assertEqual({p["umap_min_dist"] for p in umap_combos}, {0.0})
        self.assertEqual({p["umap_metric"] for p in umap_combos}, {"cosine"})

        self.assertEqual({p["pca_n_components"] for p in pca_combos}, {5, 8})

        self.assertEqual({p["n_clusters"] for p in kmeans_combos}, {5, 10, 20, 30})
        self.assertEqual({p["min_cluster_size"] for p in hdbscan_combos}, {15, 30, 50})
        self.assertEqual({p["min_samples"] for p in hdbscan_combos}, {5, 8, 10})
        self.assertEqual(
            {p["cluster_selection_method"] for p in hdbscan_combos}, {"eom", "leaf"}
        )

    def test_build_bertopic_models_returns_named_list_of_132_bertopic_objects(self) -> None:
        embedder = _CountingDeterministicEmbedder()
        named_models = build_bertopic_models(embedding_model=embedder)

        self.assertIsInstance(named_models, list)
        self.assertEqual(len(named_models), 132)

        names = [name for name, _ in named_models]
        models = [model for _, model in named_models]

        self.assertTrue(all(isinstance(name, str) and name for name in names))
        self.assertEqual(len(set(names)), 132)
        self.assertTrue(all(isinstance(m, BERTopic) for m in models))
        self.assertTrue(all(m.embedding_model is embedder for m in models))

        umap_count = sum(isinstance(m.umap_model, UMAP) for m in models)
        pca_count = sum(isinstance(m.umap_model, PCA) for m in models)
        kmeans_count = sum(isinstance(m.hdbscan_model, KMeans) for m in models)
        hdbscan_count = sum(isinstance(m.hdbscan_model, HDBSCAN) for m in models)

        self.assertEqual(umap_count, 4 * 22)
        self.assertEqual(pca_count, 2 * 22)
        self.assertEqual(kmeans_count, 6 * 4)
        self.assertEqual(hdbscan_count, 6 * 18)

    def test_build_run_name_formats_all_families(self) -> None:
        self.assertEqual(
            build_run_name(
                {
                    "dim_reduction_type": "umap",
                    "umap_n_neighbors": 10,
                    "umap_n_components": 7,
                    "cluster_type": "kmeans",
                    "n_clusters": 20,
                }
            ),
            "umap_nn10_nc7__kmeans_k20",
        )
        self.assertEqual(
            build_run_name(
                {
                    "dim_reduction_type": "pca",
                    "pca_n_components": 8,
                    "cluster_type": "hdbscan",
                    "min_cluster_size": 30,
                    "min_samples": 5,
                    "cluster_selection_method": "leaf",
                }
            ),
            "pca_nc8__hdbscan_mcs30_ms5_leaf",
        )

    def test_build_bertopic_models_respects_n_limit(self) -> None:
        embedder = _CountingDeterministicEmbedder()

        first_five = build_bertopic_models(embedding_model=embedder, n=5)
        self.assertEqual(len(first_five), 5)
        self.assertTrue(
            all(isinstance(name, str) and isinstance(m, BERTopic) for name, m in first_five)
        )

        empty = build_bertopic_models(embedding_model=embedder, n=0)
        self.assertEqual(empty, [])

        with self.assertRaises(ValueError):
            build_bertopic_models(embedding_model=embedder, n=-1)

    def test_create_bertopic_model_fixed_and_variable_components(self) -> None:
        embedder = _CountingDeterministicEmbedder()
        sample_configs = [
            {
                "dim_reduction_type": "umap",
                "umap_n_neighbors": 10,
                "umap_n_components": 7,
                "umap_min_dist": 0.0,
                "umap_metric": "cosine",
                "cluster_type": "kmeans",
                "n_clusters": 10,
            },
            {
                "dim_reduction_type": "umap",
                "umap_n_neighbors": 15,
                "umap_n_components": 10,
                "umap_min_dist": 0.0,
                "umap_metric": "cosine",
                "cluster_type": "hdbscan",
                "min_cluster_size": 30,
                "min_samples": 8,
                "cluster_selection_method": "leaf",
            },
            {
                "dim_reduction_type": "pca",
                "pca_n_components": 8,
                "cluster_type": "kmeans",
                "n_clusters": 5,
            },
            {
                "dim_reduction_type": "pca",
                "pca_n_components": 5,
                "cluster_type": "hdbscan",
                "min_cluster_size": 15,
                "min_samples": 5,
                "cluster_selection_method": "eom",
            },
        ]

        for params in sample_configs:
            tm = create_bertopic_model(params, embedding_model=embedder)

            self.assertIs(tm.embedding_model, embedder)
            self.assertIsInstance(tm.vectorizer_model, CountVectorizer)
            self.assertEqual(tm.vectorizer_model.stop_words, "english")
            self.assertEqual(tm.vectorizer_model.ngram_range, (1, 2))
            self.assertIsInstance(tm.ctfidf_model, ClassTfidfTransformer)
            self.assertTrue(tm.ctfidf_model.bm25_weighting)
            self.assertTrue(tm.ctfidf_model.reduce_frequent_words)
            self.assertIsInstance(tm.representation_model, KeyBERTInspired)

            if params["dim_reduction_type"] == "umap":
                self.assertIsInstance(tm.umap_model, UMAP)
                self.assertEqual(tm.umap_model.n_neighbors, params["umap_n_neighbors"])
                self.assertEqual(tm.umap_model.n_components, params["umap_n_components"])
                self.assertEqual(tm.umap_model.min_dist, 0.0)
                self.assertEqual(tm.umap_model.metric, "cosine")
            else:
                self.assertIsInstance(tm.umap_model, PCA)
                self.assertEqual(tm.umap_model.n_components, params["pca_n_components"])

            if params["cluster_type"] == "kmeans":
                self.assertIsInstance(tm.hdbscan_model, KMeans)
                self.assertEqual(tm.hdbscan_model.n_clusters, params["n_clusters"])
            else:
                self.assertIsInstance(tm.hdbscan_model, HDBSCAN)
                self.assertEqual(
                    tm.hdbscan_model.min_cluster_size, params["min_cluster_size"]
                )
                self.assertEqual(tm.hdbscan_model.min_samples, params["min_samples"])
                self.assertEqual(
                    tm.hdbscan_model.cluster_selection_method,
                    params["cluster_selection_method"],
                )

    def test_load_or_compute_embeddings_caches_and_reuses_in_bertopic_model(self) -> None:
        embedder = _CountingDeterministicEmbedder()
        cache_file = self.tmp_path / "embeddings_cache.npy"

        first = load_or_compute_embeddings(
            SAMPLE_DOCS,
            embedding_model=embedder,
            cache_path=cache_file,
        )
        self.assertEqual(embedder.embed_calls, 1)
        self.assertTrue(cache_file.is_file())
        self.assertEqual(first.shape, (len(SAMPLE_DOCS), 10))

        second = load_or_compute_embeddings(
            SAMPLE_DOCS,
            embedding_model=embedder,
            cache_path=cache_file,
        )
        self.assertEqual(embedder.embed_calls, 1)
        np.testing.assert_allclose(first, second)

        # Recomputes if document count changes
        shorter = load_or_compute_embeddings(
            SAMPLE_DOCS[:2],
            embedding_model=embedder,
            cache_path=cache_file,
        )
        self.assertEqual(embedder.embed_calls, 2)
        self.assertEqual(shorter.shape, (2, 10))

    def test_create_openai_embedding_model_uses_expected_config(self) -> None:
        with (
            patch.object(
                bertopic_model_module.openai, "OpenAI", return_value=MagicMock()
            ) as mock_openai,
            patch.object(bertopic_model_module, "OpenAIBackend") as mock_backend,
        ):
            bertopic_model_module.create_openai_embedding_model()

        mock_openai.assert_called_once()
        mock_backend.assert_called_once_with(
            mock_openai.return_value,
            "text-embedding-3-large",
            1,
            500,
        )

    def test_random_state_set_in_grid_and_propagated_to_submodels(self) -> None:
        embedder = _CountingDeterministicEmbedder()

        default_grid = list(build_bertopic_param_grid())
        self.assertTrue(all(p["random_state"] == DEFAULT_RANDOM_STATE for p in default_grid))

        multi_seed_grid = list(build_bertopic_param_grid(random_state=[42, 7]))
        self.assertEqual(len(multi_seed_grid), len(default_grid) * 2)
        self.assertEqual({p["random_state"] for p in multi_seed_grid}, {42, 7})

        umap_kmeans = create_bertopic_model(
            {
                "dim_reduction_type": "umap",
                "umap_n_neighbors": 10,
                "umap_n_components": 10,
                "umap_min_dist": 0.0,
                "umap_metric": "cosine",
                "cluster_type": "kmeans",
                "n_clusters": 20,
                "random_state": 7,
            },
            embedding_model=embedder,
        )
        self.assertEqual(umap_kmeans.umap_model.random_state, 7)
        self.assertEqual(umap_kmeans.hdbscan_model.random_state, 7)
        self.assertEqual(umap_kmeans.representation_model.random_state, 7)

        pca_hdbscan = create_bertopic_model(
            {
                "dim_reduction_type": "pca",
                "pca_n_components": 8,
                "cluster_type": "hdbscan",
                "min_cluster_size": 20,
                "min_samples": 5,
                "cluster_selection_method": "eom",
            },
            embedding_model=embedder,
        )
        self.assertEqual(pca_hdbscan.umap_model.random_state, DEFAULT_RANDOM_STATE)
        self.assertEqual(pca_hdbscan.representation_model.random_state, DEFAULT_RANDOM_STATE)

        self.assertEqual(
            build_run_name(
                {
                    "dim_reduction_type": "umap",
                    "umap_n_neighbors": 10,
                    "umap_n_components": 10,
                    "cluster_type": "kmeans",
                    "n_clusters": 20,
                    "random_state": DEFAULT_RANDOM_STATE,
                }
            ),
            "umap_nn10_nc10__kmeans_k20",
        )
        self.assertEqual(
            build_run_name(
                {
                    "dim_reduction_type": "umap",
                    "umap_n_neighbors": 10,
                    "umap_n_components": 10,
                    "cluster_type": "kmeans",
                    "n_clusters": 20,
                    "random_state": 7,
                }
            ),
            "umap_nn10_nc10__kmeans_k20__rs7",
        )


if __name__ == "__main__":
    unittest.main()
