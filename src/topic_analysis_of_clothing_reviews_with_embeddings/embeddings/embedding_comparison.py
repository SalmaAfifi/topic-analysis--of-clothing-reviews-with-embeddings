import logging
import re
from pathlib import Path

import chromadb
import dotenv
import numpy as np
import pandas as pd

from embedding_generator import (
    generate_embeddings,
    plot_embeddings,
    plot_embeddings_comparison,
    reduce_embeddings_2d,
)
from topic_analysis_of_clothing_reviews_with_embeddings.config import Config

dotenv.load_dotenv()

logger = logging.getLogger(__name__)

SENTENCE_TRANSFORMER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OPENAI_MODEL = "text-embedding-3-large"
DEFAULT_MODELS = [
    SENTENCE_TRANSFORMER_MODEL,
    OPENAI_MODEL,
]


def _slugify_model_name(model_name: str) -> str:
    """Convert a model name like 'BAAI/bge-small-en-v1.5' into a safe filename stem."""
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_name.strip()).strip("_")


def _to_chroma_collection_name(name: str) -> str:
    """Sanitize a string into a valid ChromaDB collection name (3-63 chars)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    cleaned = re.sub(r"\.{2,}", ".", cleaned).strip("._-")
    if len(cleaned) < 3:
        cleaned = f"col_{cleaned}"
    return cleaned[:63].rstrip("._-")


def load_reviews_from_csv(
        csv_path: str | Path,
        sample_size: int | None = None,
        random_state: int = 42,
) -> pd.DataFrame:
    """Load only the non-empty 'review' column from the staged cleaned reviews CSV."""
    csv_path = Path(csv_path)
    logger.info("Loading 'review' column from %s", csv_path)
    df = pd.read_csv(csv_path, usecols=["sentence"])

    df = df.dropna().copy()
    df["sentence"] = df["sentence"].astype(str).str.strip()
    df = df[df["sentence"] != ""].reset_index(drop=True)

    if sample_size is not None and sample_size < len(df):
        logger.info("Sampling %d of %d sentence", sample_size, len(df))
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    logger.info("Loaded %d sentence from %s", len(df), csv_path.name)
    return df


def create_chroma_collection(
        embeddings: np.ndarray,
        collection_name: str,
        documents: list[str] | None = None,
        ids: list[str] | None = None,
        client: chromadb.ClientAPI | None = None,
        batch_size: int = 5000,
) -> chromadb.Collection:
    """Create a ChromaDB collection and add the given numpy embeddings to it."""
    embeddings_arr = np.asarray(embeddings, dtype=np.float32)
    if embeddings_arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {embeddings_arr.shape}.")

    num_items = len(embeddings_arr)
    if documents is not None and len(documents) != num_items:
        raise ValueError(
            f"Length mismatch: {len(documents)} documents vs {num_items} embeddings."
        )
    if ids is not None and len(ids) != num_items:
        raise ValueError(f"Length mismatch: {len(ids)} ids vs {num_items} embeddings.")

    resolved_ids = ids if ids is not None else [str(i) for i in range(num_items)]
    chroma_client = client if client is not None else chromadb.Client()
    safe_name = _to_chroma_collection_name(collection_name)

    collection = chroma_client.get_or_create_collection(name=safe_name)

    max_batch = getattr(chroma_client, "get_max_batch_size", lambda: batch_size)()
    effective_batch_size = min(batch_size, max_batch)

    for start in range(0, num_items, effective_batch_size):
        end = start + effective_batch_size
        add_kwargs: dict[str, object] = {
            "ids": resolved_ids[start:end],
            "embeddings": embeddings_arr[start:end].tolist(),
        }
        if documents is not None:
            add_kwargs["documents"] = documents[start:end]
        collection.add(**add_kwargs)

    logger.info("Added %d embeddings to ChromaDB collection '%s'", num_items, safe_name)
    return collection


def compare_embedding_models(
        model_names: list[str],
        reviews: list[str],
        output_dir: str | Path | None = None,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        random_state: int = 42,
        openai_dimensions: int | None = None,
        openai_api_key: str | None = None,
        precomputed_embeddings: dict[str, np.ndarray] | None = None,
) -> dict[str, Path]:
    """Generate embeddings for each model from the staged review sentences CSV and save HTML plots."""
    if not model_names:
        raise ValueError("Provide at least one embedding model name.")

    config = Config()
    resolved_output_dir = Path(output_dir) if output_dir is not None else config.embedding_plot_dir_path
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: dict[str, Path] = {}
    model_coords: dict[str, np.ndarray] = {}

    for model_name in model_names:
        if precomputed_embeddings and model_name in precomputed_embeddings:
            embeddings = precomputed_embeddings[model_name]
        else:
            embeddings = generate_embeddings(
                reviews,
                model_name=model_name,
                openai_dimensions=openai_dimensions,
                openai_api_key=openai_api_key,
            )
        coords_2d = reduce_embeddings_2d(
            embeddings,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=random_state,
        )
        model_coords[model_name] = coords_2d

        plot_path = resolved_output_dir / f"{_slugify_model_name(model_name)}.html"
        plot_embeddings(
            reviews=reviews,
            coords_2d=coords_2d,
            model_name=model_name,
            output_path=plot_path,
        )
        saved_paths[model_name] = plot_path

    if len(model_names) > 1:
        comparison_path = resolved_output_dir / "embedding_comparison.html"
        plot_embeddings_comparison(
            reviews=reviews,
            model_coords=model_coords,
            output_path=comparison_path,
        )
        saved_paths["comparison"] = comparison_path

    return saved_paths


def main() -> None:
    query_review = "very bad quality, won't recommend"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )

    config = Config()
    df = load_reviews_from_csv(config.staging_review_sentences)
    reviews = df["sentence"].tolist()

    chroma_client = chromadb.Client()
    model_embeddings: dict[str, np.ndarray] = {}

    for model_name in DEFAULT_MODELS:
        embeddings = generate_embeddings(reviews, model_name=model_name)
        model_embeddings[model_name] = embeddings

        collection = create_chroma_collection(
            embeddings=embeddings,
            collection_name=model_name,
            documents=reviews,
            client=chroma_client,
        )

        query_embedding = generate_embeddings([query_review], model_name=model_name)
        results = collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=10,
        )

        print(f"\n=== Top 10 nearest reviews ({model_name}) ===")
        ids = results["ids"][0]
        docs = results["documents"][0] if results["documents"] else []
        distances = results["distances"][0] if results["distances"] else []
        for rank, (rec_id, dist, doc) in enumerate(zip(ids, distances, docs), start=1):
            print(f"{rank:2d}. [id={rec_id}, distance={dist:.4f}] {doc}")

    saved_plots = compare_embedding_models(
        model_names=DEFAULT_MODELS,
        reviews=reviews,
        output_dir=config.embedding_plot_dir_path,
        precomputed_embeddings=model_embeddings,
    )
    print("\n=== Saved embedding comparison plots ===")
    for label, path in saved_plots.items():
        print(f"{label}: {path}")


if __name__ == "__main__":
    main()
