from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder
from bertopic.dimensionality import BaseDimensionalityReduction
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer
from mlflow.tracking import MlflowClient
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer

from topic_analysis_of_clothing_reviews_with_embeddings.config import Config
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.golden_eval import (
    GOLDEN_ASPECTS,
    compute_golden_eval_nmi,
    evaluate_model_on_golden_set,
    load_golden_eval_set,
)
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.metrics import (
    compute_bertopic_metrics,
)
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.mlflow_tracking import (
    fit_and_log_bertopic,
)

SAMPLE_GOLDEN_ROWS = [
    ("runs small had to size up one size in the shoulders", "Fit/Sizing"),
    ("too tight around the waist definitely size up one", "Fit/Sizing"),
    ("sizing runs small especially through the bust and arms", "Fit/Sizing"),
    ("great dress fits very well and comfortable soft fabric", "Fabric/Material"),
    ("love the soft material and lightweight linen drape", "Fabric/Material"),
    ("super thick cotton material that is not see through", "Fabric/Material"),
    ("beautiful vibrant navy color looks gorgeous in person", "Color/Pattern"),
    ("pretty bright emerald color even nicer than the photo", "Color/Pattern"),
    ("lovely rich color and delicate floral print pattern", "Color/Pattern"),
    ("terrible quality fabric ripped after first gentle wash", "Quality/Defects"),
    ("cheap stitching snags easily and fell apart after washing", "Quality/Defects"),
    ("zipper broke and developed holes after one wear", "Quality/Defects"),
]


class _AspectEmbedder(BaseEmbedder):
    def embed(self, documents: list[str], verbose: bool = False) -> np.ndarray:
        rng = np.random.default_rng(7)
        vectors = []
        for doc in documents:
            lowered = doc.lower()
            if "size" in lowered or "tight" in lowered or "small" in lowered:
                center = np.array([1.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0])
            elif "ripped" in lowered or "snags" in lowered or "zipper" in lowered:
                center = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0])
            elif "color" in lowered or "print" in lowered or "navy" in lowered:
                center = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.0])
            else:
                center = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1])
            vectors.append((center + rng.normal(scale=0.02, size=center.shape)).astype(np.float32))
        return np.vstack(vectors)


def _make_lightweight_bertopic(n_clusters: int = 4) -> BERTopic:
    return BERTopic(
        embedding_model=_AspectEmbedder(),
        umap_model=BaseDimensionalityReduction(),
        hdbscan_model=KMeans(n_clusters=n_clusters, random_state=42, n_init="auto"),
        vectorizer_model=CountVectorizer(stop_words="english", ngram_range=(1, 2)),
        ctfidf_model=ClassTfidfTransformer(
            bm25_weighting=True, reduce_frequent_words=True
        ),
        representation_model=KeyBERTInspired(),
    )


class TestGoldenEval(unittest.TestCase):
    def test_compute_golden_eval_nmi_perfect_and_outliers(self) -> None:
        golden_df = pd.DataFrame(
            [
                {"sentence": "s1", "aspect": "Fit/Sizing"},
                {"sentence": "s2", "aspect": "Fit/Sizing"},
                {"sentence": "s3", "aspect": "Color/Pattern"},
                {"sentence": "s4", "aspect": "Color/Pattern"},
                {"sentence": "s5", "aspect": "Price/Value"},
            ]
        )
        docs = ["extra_doc", "s1", "s2", "s3", "s4", "s5"]
        topics = [99, 0, 0, 1, 1, -1]

        nmi_excl = compute_golden_eval_nmi(
            docs, topics, golden_df, exclude_outliers=True
        )
        self.assertIsNotNone(nmi_excl)
        self.assertAlmostEqual(nmi_excl, 1.0, places=12)

        nmi_incl = compute_golden_eval_nmi(
            docs, topics, golden_df, exclude_outliers=False
        )
        self.assertIsNotNone(nmi_incl)
        self.assertAlmostEqual(nmi_incl, 1.0, places=12)

    def test_compute_golden_eval_nmi_edge_cases(self) -> None:
        golden_df = pd.DataFrame(
            [
                {"sentence": "s1", "aspect": "Fit/Sizing"},
                {"sentence": "s2", "aspect": "Color/Pattern"},
            ]
        )
        # No overlap with docs -> None
        self.assertIsNone(
            compute_golden_eval_nmi(["other1", "other2"], [0, 1], golden_df)
        )
        # All matched are outliers -> None
        self.assertIsNone(compute_golden_eval_nmi(["s1", "s2"], [-1, -1], golden_df))
        # Only 1 non-outlier matched -> None
        self.assertIsNone(compute_golden_eval_nmi(["s1", "s2"], [0, -1], golden_df))
        # Length mismatch -> ValueError
        with self.assertRaises(ValueError):
            compute_golden_eval_nmi(["s1"], [0, 1], golden_df)

    def test_load_golden_eval_set_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_cols = Path(tmp_dir) / "bad_cols.csv"
            pd.DataFrame({"text": ["a"], "label": ["Fit/Sizing"]}).to_csv(
                bad_cols, index=False
            )
            with self.assertRaises(ValueError):
                load_golden_eval_set(bad_cols)

            bad_aspect = Path(tmp_dir) / "bad_aspect.csv"
            pd.DataFrame({"sentence": ["a"], "aspect": ["Unknown Aspect"]}).to_csv(
                bad_aspect, index=False
            )
            with self.assertRaises(ValueError):
                load_golden_eval_set(bad_aspect)

    def test_bundled_golden_eval_set_is_valid_and_balanced(self) -> None:
        config = Config()
        golden_df = load_golden_eval_set(config.golden_eval_set_path)

        self.assertGreaterEqual(len(golden_df), 100)
        self.assertLessEqual(len(golden_df), 200)
        self.assertEqual(golden_df["sentence"].nunique(), len(golden_df))
        self.assertEqual(set(golden_df["aspect"].unique()), set(GOLDEN_ASPECTS))

        counts = golden_df["aspect"].value_counts()
        self.assertGreaterEqual(int(counts.min()), 10)

        if config.staging_review_sentences.is_file():
            staging = pd.read_csv(config.staging_review_sentences)
            staging_sentences = set(staging["sentence"].dropna().astype(str))
            missing = set(golden_df["sentence"]) - staging_sentences
            self.assertEqual(missing, set())

    def test_evaluate_model_and_mlflow_auto_scoring(self) -> None:
        docs = [s for s, _ in SAMPLE_GOLDEN_ROWS] * 3
        golden_df = pd.DataFrame(SAMPLE_GOLDEN_ROWS, columns=["sentence", "aspect"])

        embedder = _AspectEmbedder()
        embeddings = embedder.embed(docs)
        tm = _make_lightweight_bertopic(n_clusters=4)
        topics, _ = tm.fit_transform(docs, embeddings=embeddings)

        # Direct evaluation via (docs, topics)
        direct_nmi = evaluate_model_on_golden_set(
            tm, golden_df, docs=docs, topics=topics
        )
        self.assertIsNotNone(direct_nmi)
        self.assertGreater(direct_nmi, 0.9)

        # Evaluation via topic_model.transform()
        golden_embeddings = embedder.embed(golden_df["sentence"].tolist())
        transform_nmi = evaluate_model_on_golden_set(
            tm, golden_df, embeddings=golden_embeddings
        )
        self.assertIsNotNone(transform_nmi)
        self.assertGreater(transform_nmi, 0.9)

        # compute_bertopic_metrics logs only golden_eval_nmi for golden evaluation
        all_metrics = compute_bertopic_metrics(
            topic_model=tm,
            topics=topics,
            embeddings=embeddings,
            docs=docs,
            golden_eval_df=golden_df,
        )
        golden_keys = {k for k in all_metrics if k.startswith("golden_eval_")}
        self.assertEqual(golden_keys, {"golden_eval_nmi"})
        self.assertAlmostEqual(all_metrics["golden_eval_nmi"], direct_nmi, places=12)

        # MLflow tracking auto-loads config.golden_eval_set_path and logs golden_eval_nmi
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            eval_csv = tmp_path / "eval" / "golden_eval_set.csv"
            eval_csv.parent.mkdir(parents=True, exist_ok=True)
            golden_df.to_csv(eval_csv, index=False)

            tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
            cfg = Config(
                data_dir=tmp_path,
                run_name="golden-eval-test",
                run_dir=tmp_path / "runs",
                mlflow_tracking_uri=tracking_uri,
                mlflow_experiment_name="golden-eval-exp",
                mlflow_artifact_location=tmp_path / "mlartifacts",
            )
            previous_uri = mlflow.get_tracking_uri()
            try:
                _, _, _, run_id = fit_and_log_bertopic(
                    topic_model=_make_lightweight_bertopic(n_clusters=4),
                    docs=docs,
                    embeddings=embeddings,
                    config=cfg,
                    run_name="golden_run",
                )
                client = MlflowClient(tracking_uri=tracking_uri)
                run = client.get_run(run_id)
                logged_golden_keys = {
                    k for k in run.data.metrics if k.startswith("golden_eval_")
                }
                self.assertEqual(logged_golden_keys, {"golden_eval_nmi"})
                self.assertGreater(run.data.metrics["golden_eval_nmi"], 0.9)
            finally:
                while mlflow.active_run() is not None:
                    mlflow.end_run()
                mlflow.set_tracking_uri(previous_uri)


if __name__ == "__main__":
    unittest.main()
