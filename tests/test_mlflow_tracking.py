from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import mlflow
import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder, OpenAIBackend
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.representation import KeyBERTInspired, OpenAI as OpenAIRepresentation
from bertopic.vectorizers import ClassTfidfTransformer
from mlflow.tracking import MlflowClient
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import ParameterGrid

from topic_analysis_of_clothing_reviews_with_embeddings.config import Config
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling import (
    bertopic_mlflow_run,
    build_topic_model,
    extract_bertopic_params,
    fit_and_log_bertopic,
    log_bertopic_run,
)
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling import (
    bertopic_model as bertopic_model_module,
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
    """Fast offline embedder that produces clustered vectors by review theme."""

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


class TestMlflowTracking(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="test_mlflow_bertopic_")
        self.tmp_path = Path(self._tmp_dir.name)
        self.tracking_uri = f"sqlite:///{self.tmp_path / 'mlflow.db'}"
        self.experiment_name = "test-bertopic-experiment"
        self.config = Config(
            run_name="unit_test_run",
            run_dir=self.tmp_path / "artifacts" / "runs",
            mlflow_tracking_uri=self.tracking_uri,
            mlflow_experiment_name=self.experiment_name,
            mlflow_artifact_location=self.tmp_path / "mlartifacts",
        )

    def tearDown(self) -> None:
        if mlflow.active_run() is not None:
            mlflow.end_run()
        self._tmp_dir.cleanup()

    def test_extract_bertopic_params_uses_get_params_and_excludes_secrets(self) -> None:
        fake_client = MagicMock()
        fake_client.api_key = "sk-super-secret-value"
        openai_backend = OpenAIBackend(
            fake_client,
            embedding_model="text-embedding-3-large",
            delay_in_seconds=1,
            batch_size=500,
        )
        openai_repr = OpenAIRepresentation(
            fake_client,
            model="gpt-4o-mini",
            nr_docs=20,
            chat=True,
        )
        tm = BERTopic(
            embedding_model=openai_backend,
            umap_model=BaseDimensionalityReduction(),
            hdbscan_model=KMeans(n_clusters=10, random_state=7),
            vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2)),
            ctfidf_model=ClassTfidfTransformer(
                bm25_weighting=True, reduce_frequent_words=True
            ),
            representation_model=openai_repr,
        )

        params = extract_bertopic_params(
            tm,
            extra_params={
                "dataset_path": "reviews.csv",
                "api_key": "should-never-be-logged",
                "hf_token": "secret-token",
            },
        )

        self.assertEqual(params["embedding_model"], "OpenAIBackend")
        self.assertEqual(params["embedding_model__name"], "text-embedding-3-large")
        self.assertEqual(params["umap_model"], "BaseDimensionalityReduction")
        self.assertEqual(params["hdbscan_model"], "KMeans")
        self.assertEqual(params["hdbscan_model__n_clusters"], "10")
        self.assertEqual(params["hdbscan_model__random_state"], "7")
        self.assertEqual(params["representation_model"], "OpenAI")
        self.assertEqual(params["representation_model__model"], "gpt-4o-mini")
        self.assertEqual(params["representation_model__nr_docs"], "20")
        self.assertEqual(params["representation_model__generator_kwargs"], '{"stop": "\\n"}')
        self.assertEqual(params["vectorizer_model__ngram_range"], "[1, 2]")
        self.assertEqual(params["vectorizer_model__dtype"], "int64")
        self.assertEqual(params["ctfidf_model__bm25_weighting"], "True")
        self.assertEqual(params["dataset_path"], "reviews.csv")

        for key, value in params.items():
            self.assertLessEqual(len(value), 500)
            self.assertNotIn("sk-super-secret", value)
            self.assertNotIn("should-never-be-logged", value)
            self.assertNotIn("secret-token", value)
            self.assertNotIn("api_key", key.lower())
            self.assertNotIn("token", key.lower())
            self.assertNotIn("client", key.lower())

    def test_fit_and_log_bertopic_creates_complete_mlflow_run(self) -> None:
        plot_file = self.tmp_path / "topic_barchart.html"
        plot_file.write_text("<html>chart</html>", encoding="utf-8")

        tm = _make_lightweight_bertopic(n_clusters=4)
        fitted_model, topics, _, run_id = fit_and_log_bertopic(
            topic_model=tm,
            docs=SAMPLE_DOCS,
            config=self.config,
            run_name="standalone_fit_run",
            dataset_path="data/staging/sample.csv",
            tags={"stage": "test"},
            artifact_paths=[plot_file],
            save_model=True,
        )

        self.assertEqual(len(topics), len(SAMPLE_DOCS))
        self.assertIsNotNone(fitted_model.get_topic_info())
        self.assertIsNone(mlflow.active_run())

        client = MlflowClient(tracking_uri=self.tracking_uri)
        run = client.get_run(run_id)
        self.assertEqual(run.info.status, "FINISHED")
        self.assertEqual(run.info.run_name, "standalone_fit_run")
        self.assertEqual(run.data.tags["model_framework"], "bertopic")
        self.assertEqual(run.data.tags["stage"], "test")
        self.assertEqual(run.data.params["hdbscan_model"], "KMeans")
        self.assertEqual(run.data.params["hdbscan_model__n_clusters"], "4")
        self.assertEqual(run.data.params["nr_topics"], "auto")
        self.assertEqual(run.data.params["dataset_path"], "data/staging/sample.csv")
        self.assertEqual(run.data.metrics["num_documents"], float(len(SAMPLE_DOCS)))
        self.assertEqual(run.data.metrics["num_topics"], 4.0)
        self.assertIn("cosine_silhouette_score", run.data.metrics)
        self.assertGreater(run.data.metrics["cosine_silhouette_score"], 0.8)
        self.assertIn("mean_inter_topic_centroid_similarity", run.data.metrics)
        self.assertIn("p95_inter_topic_centroid_similarity", run.data.metrics)
        self.assertIn("max_inter_topic_centroid_similarity", run.data.metrics)
        self.assertLess(run.data.metrics["max_inter_topic_centroid_similarity"], 0.2)
        self.assertGreater(run.data.metrics["fit_duration_seconds"], 0.0)

        topic_artifacts = {
            item.path for item in client.list_artifacts(run_id, path="topics")
        }
        self.assertEqual(
            topic_artifacts,
            {
                "topics/topic_info.csv",
                "topics/document_info.csv",
                "topics/topic_barchart.html",
            },
        )

        model_artifacts = {
            item.path for item in client.list_artifacts(run_id, path="model")
        }
        self.assertIn("model/config.json", model_artifacts)
        self.assertIn("model/topics.json", model_artifacts)

    def test_fit_and_log_bertopic_reuses_active_run(self) -> None:
        tm = _make_lightweight_bertopic(n_clusters=4)
        with bertopic_mlflow_run(
            run_name="outer_run", config=self.config
        ) as active_run:
            _, _, _, returned_run_id = fit_and_log_bertopic(
                topic_model=tm,
                docs=SAMPLE_DOCS,
                config=self.config,
                tags={"inner": "yes"},
            )
            self.assertEqual(returned_run_id, active_run.info.run_id)

        client = MlflowClient(tracking_uri=self.tracking_uri)
        experiment = client.get_experiment_by_name(self.experiment_name)
        self.assertIsNotNone(experiment)
        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].info.run_name, "outer_run")
        self.assertEqual(runs[0].data.tags["inner"], "yes")

    def test_log_bertopic_run_requires_active_run(self) -> None:
        tm = _make_lightweight_bertopic(n_clusters=4)
        with self.assertRaises(RuntimeError):
            log_bertopic_run(tm)

    def test_main_logs_grid_runs_with_combination_names_and_plots_dir(self) -> None:
        sample_csv = (
            self.tmp_path / "staging" / "womens_clothing_e-commerce_review_sentences.csv"
        )
        sample_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"sentence": SAMPLE_DOCS}).to_csv(sample_csv, index=False)

        run_config = Config(
            data_dir=self.tmp_path,
            run_name="main_pipeline_test",
            run_dir=self.tmp_path / "artifacts" / "runs",
            mlflow_tracking_uri=self.tracking_uri,
            mlflow_experiment_name=self.experiment_name,
            mlflow_artifact_location=self.tmp_path / "mlartifacts",
        )
        test_grid = ParameterGrid(
            [
                {
                    "dim_reduction_type": ["pca"],
                    "pca_n_components": [5, 6],
                    "cluster_type": ["kmeans"],
                    "n_clusters": [4],
                }
            ]
        )

        with (
            patch.object(
                bertopic_model_module,
                "OpenAIBackend",
                return_value=_DeterministicEmbedder("text-embedding-3-large"),
            ),
            patch.object(
                bertopic_model_module.openai,
                "OpenAI",
                return_value=MagicMock(),
            ),
        ):
            fitted_models = bertopic_model_module.main(
                config=run_config,
                param_grid=test_grid,
            )

        self.assertEqual(
            [name for name, _ in fitted_models],
            ["pca_nc5__kmeans_k4", "pca_nc6__kmeans_k4"],
        )

        for combo_name in ("pca_nc5__kmeans_k4", "pca_nc6__kmeans_k4"):
            combo_config = Config(
                data_dir=self.tmp_path,
                run_name=combo_name,
                run_dir=run_config.run_dir,
                mlflow_tracking_uri=self.tracking_uri,
                mlflow_experiment_name=self.experiment_name,
                mlflow_artifact_location=self.tmp_path / "mlartifacts",
            )
            self.assertTrue(combo_config.bertopic_model_plots_dir.is_dir())
            self.assertTrue(combo_config.topic_model_info.is_file())
            self.assertTrue(combo_config.datamap_plot_path.is_file())
            self.assertTrue(combo_config.topic_barchart_plot_path.is_file())
            self.assertTrue(combo_config.documents_plot_path.is_file())

        client = MlflowClient(tracking_uri=self.tracking_uri)
        experiment = client.get_experiment_by_name(self.experiment_name)
        self.assertIsNotNone(experiment)
        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        self.assertEqual(len(runs), 2)
        self.assertEqual(
            {r.info.run_name for r in runs},
            {"pca_nc5__kmeans_k4", "pca_nc6__kmeans_k4"},
        )

        for run in runs:
            self.assertEqual(run.info.status, "FINISHED")
            self.assertEqual(run.data.metrics["num_topics"], 4.0)
            self.assertEqual(run.data.metrics["num_documents"], float(len(SAMPLE_DOCS)))
            self.assertIn("cosine_silhouette_score", run.data.metrics)
            self.assertGreater(run.data.metrics["cosine_silhouette_score"], 0.8)
            self.assertIn("mean_inter_topic_centroid_similarity", run.data.metrics)
            self.assertIn("p95_inter_topic_centroid_similarity", run.data.metrics)
            self.assertIn("max_inter_topic_centroid_similarity", run.data.metrics)
            self.assertLess(run.data.metrics["max_inter_topic_centroid_similarity"], 0.2)
            topic_artifacts = {
                item.path for item in client.list_artifacts(run.info.run_id, path="topics")
            }
            self.assertEqual(
                topic_artifacts,
                {
                    "topics/topic_info.csv",
                    "topics/document_info.csv",
                    "topics/document_datamap.html",
                    "topics/documents.html",
                    "topics/topic_barchart.html",
                },
            )

    def test_standalone_build_topic_model_logs_to_mlflow(self) -> None:
        with (
            patch.object(
                bertopic_model_module,
                "OpenAIBackend",
                return_value=_DeterministicEmbedder("text-embedding-3-large"),
            ),
            patch.object(
                bertopic_model_module.openai,
                "OpenAI",
                return_value=MagicMock(),
            ),
            patch.object(
                bertopic_model_module,
                "KMeans",
                return_value=KMeans(n_clusters=4, random_state=42, n_init="auto"),
            ),
        ):
            tm = build_topic_model(
                SAMPLE_DOCS,
                config=self.config,
                run_name="direct_build_call",
            )

        self.assertIsNotNone(tm.get_topic_info())
        client = MlflowClient(tracking_uri=self.tracking_uri)
        experiment = client.get_experiment_by_name(self.experiment_name)
        self.assertIsNotNone(experiment)
        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].info.run_name, "direct_build_call")

    def test_fit_and_log_bertopic_auto_reduces_topics_before_evaluation(self) -> None:
        # 12 clusters over 4 true semantic themes produces redundant sub-topics
        # that automatic topic reduction merges before metrics are logged.
        tm_reduced = _make_lightweight_bertopic(n_clusters=12)
        with patch.object(
            tm_reduced,
            "reduce_topics",
            wraps=tm_reduced.reduce_topics,
        ) as spy_reduce:
            fitted_reduced, reduced_topics, _, reduced_run_id = fit_and_log_bertopic(
                topic_model=tm_reduced,
                docs=SAMPLE_DOCS,
                config=self.config,
                run_name="auto_reduced_run",
            )
            spy_reduce.assert_called_once_with(SAMPLE_DOCS, nr_topics="auto")

        client = MlflowClient(tracking_uri=self.tracking_uri)
        reduced_run = client.get_run(reduced_run_id)
        self.assertEqual(reduced_run.data.params["nr_topics"], "auto")
        self.assertEqual(
            reduced_run.data.metrics["num_topics"],
            float(len({t for t in reduced_topics if t != -1})),
        )
        self.assertLess(reduced_run.data.metrics["num_topics"], 12.0)
        self.assertEqual(fitted_reduced.nr_topics, "auto")

        # Opting out via reduce_topics=False preserves the unreduced 12 clusters.
        tm_unreduced = _make_lightweight_bertopic(n_clusters=12)
        _, _, _, unreduced_run_id = fit_and_log_bertopic(
            topic_model=tm_unreduced,
            docs=SAMPLE_DOCS,
            config=self.config,
            run_name="unreduced_run",
            reduce_topics=False,
        )
        unreduced_run = client.get_run(unreduced_run_id)
        self.assertEqual(unreduced_run.data.params["nr_topics"], "None")
        self.assertEqual(unreduced_run.data.metrics["num_topics"], 12.0)


if __name__ == "__main__":
    unittest.main()
