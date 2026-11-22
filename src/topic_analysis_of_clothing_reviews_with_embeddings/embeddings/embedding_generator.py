import html
import logging
import os
import re
import textwrap
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from openai import OpenAI
from plotly.subplots import make_subplots
from sentence_transformers import SentenceTransformer
from umap import UMAP

logger = logging.getLogger(__name__)

OPENAI_EMBEDDING_MODELS = {
    "text-embedding-3-large",
    "text-embedding-3-small",
    "text-embedding-ada-002",
}
MARKER_COLOR = "#1f77b4"


def _is_openai_model(model_name: str) -> bool:
    """Return True if model_name refers to an OpenAI embedding model."""
    return (
            model_name in OPENAI_EMBEDDING_MODELS
            or model_name.startswith("openai:")
            or model_name.startswith("text-embedding-")
    )


def _resolve_openai_model_name(model_name: str) -> str:
    """Strip an optional 'openai:' prefix from an OpenAI model name."""
    return model_name.removeprefix("openai:").strip()


def _format_hover_text(text: str, width: int = 80, max_chars: int = 500) -> str:
    """Escape and line-wrap a review so it reads cleanly inside Plotly hover tooltips."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "..."
    return "<br>".join(textwrap.wrap(html.escape(cleaned), width=width))


def generate_openai_embeddings(
        reviews: list[str],
        model_name: str = "text-embedding-3-large",
        batch_size: int = 256,
        dimensions: int | None = None,
        normalize: bool = True,
        api_key: str | None = None,
) -> np.ndarray:
    """Encode reviews into dense embeddings using the OpenAI Embeddings API."""
    resolved_model = _resolve_openai_model_name(model_name)
    resolved_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_key:
        raise ValueError(
            "OpenAI API key is required for OpenAI embedding models. "
            "Set the OPENAI_API_KEY environment variable or pass api_key explicitly."
        )

    client = OpenAI(api_key=resolved_key)
    all_vectors: list[list[float]] = []
    total_batches = (len(reviews) + batch_size - 1) // batch_size

    logger.info(
        "Encoding %d reviews with OpenAI model '%s' in %d batch(es)",
        len(reviews),
        resolved_model,
        total_batches,
    )
    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch = reviews[start: start + batch_size]

        request_kwargs: dict[str, object] = {
            "model": resolved_model,
            "input": batch,
        }
        if dimensions is not None:
            request_kwargs["dimensions"] = dimensions

        response = client.embeddings.create(**request_kwargs)
        ordered = sorted(response.data, key=lambda item: item.index)
        all_vectors.extend(item.embedding for item in ordered)
        logger.info(
            "OpenAI batch %d/%d complete (%d/%d reviews)",
            batch_idx + 1,
            total_batches,
            len(all_vectors),
            len(reviews),
        )

    embeddings = np.asarray(all_vectors, dtype=np.float32)
    if normalize and len(embeddings) > 0:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        embeddings = embeddings / norms

    logger.info("Generated OpenAI embeddings with shape %s", embeddings.shape)
    return embeddings


def generate_embeddings(
        reviews: list[str],
        model_name: str,
        batch_size: int = 64,
        normalize: bool = True,
        show_progress_bar: bool = True,
        openai_dimensions: int | None = None,
        openai_api_key: str | None = None,
) -> np.ndarray:
    """Encode reviews into dense embeddings using OpenAI or SentenceTransformer."""
    if _is_openai_model(model_name):
        return generate_openai_embeddings(
            reviews=reviews,
            model_name=model_name,
            batch_size=max(batch_size, 256),
            dimensions=openai_dimensions,
            normalize=normalize,
            api_key=openai_api_key,
        )

    logger.info("Loading embedding model: %s", model_name)
    model = SentenceTransformer(model_name)

    logger.info("Encoding %d reviews with %s", len(reviews), model_name)
    embeddings = model.encode(
        reviews,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
    )
    logger.info("Generated embeddings with shape %s", embeddings.shape)
    return embeddings


def reduce_embeddings_2d(
        embeddings: np.ndarray,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        metric: str = "cosine",
        random_state: int = 42,
) -> np.ndarray:
    """Project high-dimensional embeddings into 2D coordinates using UMAP."""
    effective_neighbors = min(n_neighbors, max(2, len(embeddings) - 1))
    logger.info(
        "Running UMAP (n_neighbors=%d, min_dist=%.3f, metric=%s)",
        effective_neighbors,
        min_dist,
        metric,
    )
    reducer = UMAP(
        n_neighbors=effective_neighbors,
        n_components=2,
        min_dist=min_dist,
        metric=metric,
        random_state=random_state,
    )
    return reducer.fit_transform(embeddings)


def _make_scatter_trace(
        coords_2d: np.ndarray,
        hover_texts: list[str],
        name: str,
) -> go.Scattergl:
    """Build a single-color scatter trace that displays each point's review on hover."""
    return go.Scattergl(
        x=coords_2d[:, 0],
        y=coords_2d[:, 1],
        mode="markers",
        name=name,
        showlegend=False,
        marker=dict(size=6, opacity=0.7, color=MARKER_COLOR),
        customdata=hover_texts,
        hovertemplate="%{customdata}<extra></extra>",
    )


def plot_embeddings(
        reviews: list[str],
        coords_2d: np.ndarray,
        model_name: str,
        output_path: str | Path | None = None,
) -> go.Figure:
    """Create an interactive 2D scatter plot displaying each embedding's review on hover."""
    if len(reviews) != len(coords_2d):
        raise ValueError(
            f"Row count mismatch: df has {len(reviews)} rows but coords_2d has {len(coords_2d)}."
        )

    hover_texts = [_format_hover_text(r) for r in reviews]
    fig = go.Figure(data=[_make_scatter_trace(coords_2d, hover_texts, name=model_name)])
    fig.update_layout(
        title=f"2D Embedding Projection (UMAP) — {model_name}",
        xaxis_title="UMAP 1",
        yaxis_title="UMAP 2",
        template="plotly_white",
        hoverlabel=dict(align="left", bgcolor="white", font_size=12),
        height=750,
    )

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_file))
        logger.info("Saved embedding plot to %s", output_file)

    return fig


def plot_embeddings_comparison(
        reviews: list[str],
        model_coords: dict[str, np.ndarray],
        output_path: str | Path | None = None,
) -> go.Figure:
    """Build a side-by-side Plotly comparison figure across multiple embedding models."""
    model_names = list(model_coords.keys())
    hover_texts = [_format_hover_text(r) for r in reviews]

    fig = make_subplots(
        rows=1,
        cols=len(model_names),
        subplot_titles=model_names,
        horizontal_spacing=0.05,
    )

    for col_idx, model_name in enumerate(model_names, start=1):
        fig.add_trace(
            _make_scatter_trace(model_coords[model_name], hover_texts, name=model_name),
            row=1,
            col=col_idx,
        )
        fig.update_xaxes(title_text="UMAP 1", row=1, col=col_idx)
        fig.update_yaxes(title_text="UMAP 2", row=1, col=col_idx)

    fig.update_layout(
        title="Embedding Model Comparison (2D UMAP)",
        template="plotly_white",
        hoverlabel=dict(align="left", bgcolor="white", font_size=12),
        height=700,
        width=max(1100, 600 * len(model_names)),
    )

    if output_path is not None:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_file))
        logger.info("Saved side-by-side comparison plot to %s", output_file)

    return fig
