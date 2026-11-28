from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import dotenv
import mlflow
import numpy as np
import openai
import pandas as pd
import plotly.graph_objects as go
from bertopic import BERTopic
from bertopic.backend import OpenAIBackend
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import ParameterGrid

from topic_analysis_of_clothing_reviews_with_embeddings.config import Config
from topic_analysis_of_clothing_reviews_with_embeddings.date_etl.extract import extract
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.grid_search import (
    build_bertopic_models,
)
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.mlflow_tracking import (
    bertopic_mlflow_run,
    fit_and_log_bertopic,
)

logger = logging.getLogger(__name__)

OPENAI_EMBEDDING_MODEL_NAME = "text-embedding-3-large"
OPENAI_EMBEDDING_DELAY_SECONDS = 1
OPENAI_EMBEDDING_BATCH_SIZE = 500


def create_openai_embedding_model() -> OpenAIBackend:
    """Create the OpenAI embedding backend used by BERTopic."""
    client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return OpenAIBackend(
        client,
        OPENAI_EMBEDDING_MODEL_NAME,
        OPENAI_EMBEDDING_DELAY_SECONDS,
        OPENAI_EMBEDDING_BATCH_SIZE,
    )


def load_or_compute_embeddings(
    docs: Sequence[str],
    *,
    embedding_model: Any | None = None,
    cache_path: str | Path | None = None,
) -> np.ndarray:
    """Compute document embeddings once, optionally loading/saving them via an .npy cache."""
    docs_list = list(docs)
    resolved_cache = Path(cache_path) if cache_path is not None else None

    if resolved_cache is not None and resolved_cache.is_file():
        cached = np.load(resolved_cache)
        if len(cached) == len(docs_list):
            logger.info(
                "Loaded cached embeddings from %s with shape %s",
                resolved_cache,
                cached.shape,
            )
            return cached
        logger.warning(
            "Cached embeddings at %s have %d rows (expected %d); recomputing.",
            resolved_cache,
            len(cached),
            len(docs_list),
        )

    resolved_embedding_model = (
        embedding_model if embedding_model is not None else create_openai_embedding_model()
    )
    logger.info("Computing embeddings for %d documents...", len(docs_list))
    embeddings = np.asarray(resolved_embedding_model.embed(docs_list, verbose=True))

    if resolved_cache is not None:
        resolved_cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(resolved_cache, embeddings)
        logger.info("Saved embeddings cache to %s", resolved_cache)

    return embeddings


def map_topics_to_reviews(
    sent_df: pd.DataFrame,
    topics: list[int],
    topic_model: BERTopic,
    reviews_df: pd.DataFrame,
) -> pd.DataFrame:
    """Map sentence-level topics back to parent reviews as multi-topic tags."""
    topic_info = topic_model.get_topic_info().set_index("Topic")["Name"].to_dict()

    tagged_sentences = sent_df.copy()
    tagged_sentences["Topic"] = topics
    tagged_sentences["TopicName"] = tagged_sentences["Topic"].map(topic_info)

    def _unique_non_outlier(series: pd.Series) -> list:
        valid = [val for val in series if val != -1 and not str(val).startswith("-1_")]
        return list(dict.fromkeys(valid)) if valid else [-1]

    grouped = (
        tagged_sentences.groupby("Review ID")
        .agg(
            topic_ids=("Topic", _unique_non_outlier),
            topic_names=("TopicName", _unique_non_outlier),
        )
        .reset_index()
    )

    merged = reviews_df.merge(grouped, on="Review ID", how="left")
    merged["topic_ids"] = merged["topic_ids"].apply(
        lambda x: x if isinstance(x, list) else [-1]
    )
    merged["topic_names"] = merged["topic_names"].apply(
        lambda x: x if isinstance(x, list) else ["-1_outlier"]
    )
    return merged


def build_topic_model(
    docs: list[str],
    *,
    topic_model: BERTopic | None = None,
    embeddings: np.ndarray | None = None,
    embedding_model: Any | None = None,
    config: Config | None = None,
    run_name: str | None = None,
    dataset_path: str | Path | None = None,
    reduce_topics: bool = True,
    nr_topics: int | str = "auto",
    save_model: bool = False,
) -> BERTopic:
    """Fit a BERTopic model (or a default one if omitted) and log the run to MLflow."""
    if topic_model is None:
        vectorizer_model = CountVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
        )
        cluster_model = KMeans(n_clusters=20)
        ctfidf_model = ClassTfidfTransformer(
            bm25_weighting=True,
            reduce_frequent_words=True,
        )
        keybert_representation_model = KeyBERTInspired()
        resolved_embedding_model = (
            embedding_model
            if embedding_model is not None
            else create_openai_embedding_model()
        )
        topic_model = BERTopic(
            embedding_model=resolved_embedding_model,
            hdbscan_model=cluster_model,
            vectorizer_model=vectorizer_model,
            ctfidf_model=ctfidf_model,
            representation_model=keybert_representation_model,
        )

    resolved_embeddings = np.asarray(embeddings) if embeddings is not None else None
    resolved_run_name = run_name or (config.run_name if config is not None else None)

    topic_model, _, _, _ = fit_and_log_bertopic(
        topic_model=topic_model,
        docs=docs,
        embeddings=resolved_embeddings,
        config=config,
        run_name=resolved_run_name,
        dataset_path=dataset_path,
        reduce_topics=reduce_topics,
        nr_topics=nr_topics,
        save_model=save_model,
    )

    return topic_model


def visualize_documents_datamap(
    topic_model: BERTopic,
    output_path: str | Path | None,
) -> go.Figure:
    """Visualize review topics interactively using BERTopic's intertopic distance map."""
    fig = topic_model.visualize_topics()

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_file))

    return fig


def visualize_topic_barchart(
    topic_model: BERTopic,
    output_path: str | Path | None,
    top_n_topics: int = 12,
) -> go.Figure:
    """Visualize top c-TF-IDF words per topic as an interactive Plotly barchart."""
    fig = topic_model.visualize_barchart(top_n_topics=top_n_topics)

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_file))

    return fig


def visualize_documents(
    topic_model: BERTopic,
    docs: Sequence[str],
    embeddings: np.ndarray,
    output_path: str | Path | None,
) -> go.Figure:
    """Visualize documents and their assigned topics interactively using BERTopic."""
    fig = topic_model.visualize_documents(list(docs), embeddings=embeddings)

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_file))

    return fig


def main(
    config: Config | None = None,
    *,
    param_grid: ParameterGrid | None = None,
    n: int | None = None,
    reduce_topics: bool = True,
    nr_topics: int | str = "auto",
    save_model: bool = False,
) -> list[tuple[str, BERTopic]]:
    dotenv.load_dotenv()
    resolved_config = config or Config()
    sent_df: pd.DataFrame = extract(resolved_config.staging_review_sentences)
    sentences: list[str] = sent_df["sentence"].tolist()

    embedding_model = create_openai_embedding_model()
    embeddings_cache_path = (
        resolved_config.run_dir / f"embeddings_{OPENAI_EMBEDDING_MODEL_NAME}.npy"
    )
    embeddings = load_or_compute_embeddings(
        sentences,
        embedding_model=embedding_model,
        cache_path=embeddings_cache_path,
    )

    named_models = build_bertopic_models(
        param_grid=param_grid,
        embedding_model=embedding_model,
        n=n,
    )
    total_models = len(named_models)
    fitted_models: list[tuple[str, BERTopic]] = []

    for idx, (model_run_name, topic_model) in enumerate(named_models, start=1):
        logger.info("[%d/%d] Fitting BERTopic model '%s'", idx, total_models, model_run_name)
        run_config = replace(resolved_config, run_name=model_run_name)

        with bertopic_mlflow_run(run_name=model_run_name, config=run_config):
            fitted_model, _, _, _ = fit_and_log_bertopic(
                topic_model=topic_model,
                docs=sentences,
                embeddings=embeddings,
                config=run_config,
                run_name=model_run_name,
                dataset_path=resolved_config.staging_review_sentences,
                reduce_topics=reduce_topics,
                nr_topics=nr_topics,
                save_model=save_model,
            )

            run_config.bertopic_model_plots_dir.mkdir(parents=True, exist_ok=True)
            fitted_model.get_topic_info().to_csv(
                run_config.topic_model_info, index=False
            )

            try:
                visualize_documents_datamap(fitted_model, run_config.datamap_plot_path)
            except Exception as exc:
                logger.warning(
                    "Could not generate intertopic distance map for '%s': %s",
                    model_run_name,
                    exc,
                )

            try:
                visualize_topic_barchart(
                    fitted_model, run_config.topic_barchart_plot_path
                )
            except Exception as exc:
                logger.warning(
                    "Could not generate topic barchart for '%s': %s",
                    model_run_name,
                    exc,
                )

            try:
                visualize_documents(
                    fitted_model,
                    sentences,
                    embeddings,
                    run_config.documents_plot_path,
                )
            except Exception as exc:
                logger.warning(
                    "Could not generate documents visualization for '%s': %s",
                    model_run_name,
                    exc,
                )

            mlflow.log_artifacts(
                str(run_config.bertopic_model_plots_dir),
                artifact_path="topics",
            )

        fitted_models.append((model_run_name, fitted_model))

    return fitted_models


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        # Use logging.DEBUG for more detail
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main(n=5)
