from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import islice
from typing import Any

from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from bertopic.vectorizers import ClassTfidfTransformer
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import ParameterGrid
from umap import UMAP

DEFAULT_RANDOM_STATE = 42


def _default_embedding_model() -> Any:
    from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.bertopic_model import (
        create_openai_embedding_model,
    )

    return create_openai_embedding_model()

UMAP_GRID: dict[str, list[Any]] = {
    "dim_reduction_type": ["umap"],
    "umap_n_neighbors": [10, 15],
    "umap_n_components": [7, 10],
    "umap_min_dist": [0.0],
    "umap_metric": ["cosine"],
}

PCA_GRID: dict[str, list[Any]] = {
    "dim_reduction_type": ["pca"],
    "pca_n_components": [5, 8],
}

KMEANS_GRID: dict[str, list[Any]] = {
    "cluster_type": ["kmeans"],
    "n_clusters": [5, 10, 20, 30],
}

HDBSCAN_GRID: dict[str, list[Any]] = {
    "cluster_type": ["hdbscan"],
    "min_cluster_size": [15, 30, 50],
    "min_samples": [5, 8, 10],
    "cluster_selection_method": ["eom", "leaf"],
}


def build_bertopic_param_grid(
    random_state: int | Sequence[int] | None = DEFAULT_RANDOM_STATE,
) -> ParameterGrid:
    """Return a ParameterGrid covering all configured dimensionality-reduction and clustering combinations."""
    random_states = (
        list(random_state)
        if isinstance(random_state, Sequence) and not isinstance(random_state, (str, bytes))
        else [random_state]
    )
    return ParameterGrid(
        [
            {**dim_grid, **cluster_grid, "random_state": random_states}
            for dim_grid in (UMAP_GRID, PCA_GRID)
            for cluster_grid in (KMEANS_GRID, HDBSCAN_GRID)
        ]
    )


def create_dim_reduction_model(
    params: Mapping[str, Any],
    *,
    random_state: int | None = DEFAULT_RANDOM_STATE,
) -> UMAP | PCA:
    """Instantiate the dimensionality-reduction model specified by a grid parameter dict."""
    resolved_random_state = params.get("random_state", random_state)
    dim_type = params["dim_reduction_type"]
    if dim_type == "umap":
        return UMAP(
            n_neighbors=params["umap_n_neighbors"],
            n_components=params["umap_n_components"],
            min_dist=params.get("umap_min_dist", 0.0),
            metric=params.get("umap_metric", "cosine"),
            random_state=resolved_random_state,
        )
    if dim_type == "pca":
        return PCA(
            n_components=params["pca_n_components"],
            random_state=resolved_random_state,
        )
    raise ValueError(f"Unsupported dim_reduction_type: {dim_type!r}")


def create_cluster_model(
    params: Mapping[str, Any],
    *,
    random_state: int | None = DEFAULT_RANDOM_STATE,
) -> KMeans | HDBSCAN:
    """Instantiate the clustering model specified by a grid parameter dict."""
    resolved_random_state = params.get("random_state", random_state)
    cluster_type = params["cluster_type"]
    if cluster_type == "kmeans":
        return KMeans(
            n_clusters=params["n_clusters"],
            random_state=resolved_random_state,
        )
    if cluster_type == "hdbscan":
        return HDBSCAN(
            min_cluster_size=params["min_cluster_size"],
            min_samples=params["min_samples"],
            metric="euclidean",
            cluster_selection_method=params["cluster_selection_method"],
            prediction_data=True,
        )
    raise ValueError(f"Unsupported cluster_type: {cluster_type!r}")


def create_bertopic_model(
    params: Mapping[str, Any],
    *,
    embedding_model: Any | None = None,
    random_state: int | None = DEFAULT_RANDOM_STATE,
) -> BERTopic:
    """Build a BERTopic instance for one parameter combination."""
    resolved_random_state = params.get("random_state", random_state)
    vectorizer_model = CountVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
    )
    ctfidf_model = ClassTfidfTransformer(
        bm25_weighting=True,
        reduce_frequent_words=True,
    )
    representation_model = (
        KeyBERTInspired(random_state=resolved_random_state)
        if resolved_random_state is not None
        else KeyBERTInspired()
    )
    resolved_embedding_model = (
        embedding_model if embedding_model is not None else _default_embedding_model()
    )
    dim_model = create_dim_reduction_model(params, random_state=resolved_random_state)
    cluster_model = create_cluster_model(params, random_state=resolved_random_state)

    return BERTopic(
        embedding_model=resolved_embedding_model,
        umap_model=dim_model,
        hdbscan_model=cluster_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        representation_model=representation_model,
    )


def build_run_name(params: Mapping[str, Any]) -> str:
    """Create a short, unique run title describing a BERTopic grid configuration for MLflow."""
    if params["dim_reduction_type"] == "umap":
        dim_part = f"umap_nn{params['umap_n_neighbors']}_nc{params['umap_n_components']}"
    else:
        dim_part = f"pca_nc{params['pca_n_components']}"

    if params["cluster_type"] == "kmeans":
        cluster_part = f"kmeans_k{params['n_clusters']}"
    else:
        cluster_part = (
            f"hdbscan_mcs{params['min_cluster_size']}"
            f"_ms{params['min_samples']}"
            f"_{params['cluster_selection_method']}"
        )

    run_name = f"{dim_part}__{cluster_part}"
    random_state = params.get("random_state")
    if random_state is not None and random_state != DEFAULT_RANDOM_STATE:
        run_name = f"{run_name}__rs{random_state}"

    return run_name


def build_bertopic_models(
    param_grid: ParameterGrid | None = None,
    *,
    embedding_model: Any | None = None,
    n: int | None = None,
    random_state: int | Sequence[int] | None = DEFAULT_RANDOM_STATE,
) -> list[tuple[str, BERTopic]]:
    """Return ``(run_name, BERTopic)`` pairs for the grid (or its first ``n`` combinations)."""
    if n is not None and n < 0:
        raise ValueError(f"n must be non-negative, got {n}")

    resolved_grid = (
        param_grid
        if param_grid is not None
        else build_bertopic_param_grid(random_state=random_state)
    )
    fallback_random_state = (
        random_state
        if random_state is None or isinstance(random_state, int)
        else DEFAULT_RANDOM_STATE
    )
    selected_params = islice(resolved_grid, n) if n is not None else resolved_grid
    resolved_embedding_model = (
        embedding_model if embedding_model is not None else _default_embedding_model()
    )
    return [
        (
            build_run_name(params),
            create_bertopic_model(
                params,
                embedding_model=resolved_embedding_model,
                random_state=fallback_random_state,
            ),
        )
        for params in selected_params
    ]
