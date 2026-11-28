from __future__ import annotations

import json
import logging
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import bertopic
import mlflow
import numpy as np
import pandas as pd
from bertopic import BERTopic
from bertopic.backend import BaseEmbedder

from topic_analysis_of_clothing_reviews_with_embeddings.config import Config
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.golden_eval import (
    load_golden_eval_set,
)
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.metrics import (
    compute_bertopic_metrics,
)

logger = logging.getLogger(__name__)

_MAX_PARAM_LEN = 500
_SENSITIVE_PATTERNS = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
    "auth",
    "client",
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(pattern in lowered for pattern in _SENSITIVE_PATTERNS)


def _json_default(obj: Any) -> str:
    return str(obj) if isinstance(obj, Path) else getattr(obj, "__name__", type(obj).__name__)


def _serialize_param(value: Any) -> str:
    if value is None or isinstance(value, (bool, int, float, str, Path)):
        text = str(value)
    elif isinstance(value, (Mapping, tuple, list)):
        text = json.dumps(value, default=_json_default)
    else:
        text = _json_default(value)
    return text if len(text) <= _MAX_PARAM_LEN else f"{text[: _MAX_PARAM_LEN - 3]}..."


def extract_bertopic_params(
    topic_model: BERTopic,
    extra_params: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Extract all MLflow-safe parameters from BERTopic.get_params(deep=True)."""
    params: dict[str, str] = {
        key: _serialize_param(value)
        for key, value in topic_model.get_params(deep=True).items()
        if not _is_sensitive_key(key)
    }

    emb = getattr(topic_model, "embedding_model", None)
    if emb is not None and not isinstance(emb, str):
        model_attr = getattr(emb, "embedding_model", None)
        emb_name = (
            model_attr
            if isinstance(model_attr, str)
            else getattr(emb, "model_name", None)
            or getattr(getattr(model_attr, "model_card_data", None), "base_model", None)
        )
        if isinstance(emb_name, str) and emb_name:
            params["embedding_model__name"] = _serialize_param(emb_name)

    for key, value in (extra_params or {}).items():
        key_str = str(key)
        if not _is_sensitive_key(key_str):
            params[key_str] = _serialize_param(value)

    return params


def configure_mlflow(
    config: Config | None = None,
    *,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
) -> str:
    """Configure the MLflow tracking URI and experiment, returning the experiment ID."""
    resolved = config or Config()
    mlflow.set_tracking_uri(tracking_uri or resolved.mlflow_tracking_uri)
    experiment = mlflow.set_experiment(experiment_name or resolved.mlflow_experiment_name)
    return experiment.experiment_id


@contextmanager
def bertopic_mlflow_run(
    run_name: str | None = None,
    *,
    config: Config | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    tags: Mapping[str, str] | None = None,
    nested: bool = False,
) -> Iterator[mlflow.ActiveRun]:
    """Configure MLflow and manage a tracked run for a BERTopic model."""
    resolved = config or Config()
    configure_mlflow(resolved, tracking_uri=tracking_uri, experiment_name=experiment_name)

    resolved_run_name = run_name or resolved.run_name
    run_tags = {
        "model_framework": "bertopic",
        "bertopic_version": bertopic.__version__,
        **({str(k): str(v) for k, v in tags.items()} if tags else {}),
    }

    with mlflow.start_run(
        run_name=resolved_run_name,
        tags=run_tags,
        nested=nested,
    ) as active_run:
        logger.info(
            "Started MLflow run '%s' (run_id=%s)",
            resolved_run_name,
            active_run.info.run_id,
        )
        yield active_run


def log_bertopic_artifacts(
    topic_model: BERTopic,
    *,
    docs: Sequence[str] | None = None,
    artifact_paths: Sequence[str | Path] | None = None,
    log_topic_info: bool = True,
    log_document_info: bool = True,
    save_model: bool = False,
) -> None:
    """Log topic/document tables, extra files (e.g. plots), and optionally the saved model."""
    with tempfile.TemporaryDirectory(prefix="bertopic_mlflow_") as tmp_dir:
        tmp_path = Path(tmp_dir)

        if log_topic_info:
            topic_info_csv = tmp_path / "topic_info.csv"
            topic_model.get_topic_info().to_csv(topic_info_csv, index=False)
            mlflow.log_artifact(str(topic_info_csv), artifact_path="topics")

        if log_document_info and docs is not None:
            try:
                doc_info_csv = tmp_path / "document_info.csv"
                topic_model.get_document_info(list(docs)).to_csv(doc_info_csv, index=False)
                mlflow.log_artifact(str(doc_info_csv), artifact_path="topics")
            except Exception as exc:
                logger.warning("Could not log document_info artifact: %s", exc)

        if save_model:
            model_dir = tmp_path / "bertopic_model"
            emb = getattr(topic_model, "embedding_model", None)
            try:
                topic_model.save(
                    str(model_dir),
                    serialization="safetensors",
                    save_ctfidf=True,
                    save_embedding_model=emb if isinstance(emb, str) else False,
                )
                mlflow.log_artifacts(str(model_dir), artifact_path="model")
            except Exception as exc:
                logger.warning("Could not serialize/log BERTopic model: %s", exc)

    for path in artifact_paths or ():
        artifact = Path(path)
        if artifact.is_file():
            mlflow.log_artifact(str(artifact), artifact_path="topics")
        elif artifact.is_dir():
            mlflow.log_artifacts(str(artifact), artifact_path=f"topics/{artifact.name}")
        else:
            logger.warning("Skipping missing artifact path: %s", artifact)


def _resolve_golden_eval_df(
    golden_eval_df: pd.DataFrame | None = None,
    golden_eval_path: str | Path | None = None,
    config: Config | None = None,
) -> pd.DataFrame | None:
    if golden_eval_df is not None:
        return golden_eval_df

    candidate_path = (
        Path(golden_eval_path)
        if golden_eval_path is not None
        else (config.golden_eval_set_path if config is not None else None)
    )
    if candidate_path is not None and candidate_path.is_file():
        return load_golden_eval_set(candidate_path)
    return None


def log_bertopic_run(
    topic_model: BERTopic,
    *,
    docs: Sequence[str] | None = None,
    embeddings: np.ndarray | None = None,
    topics: Sequence[int] | None = None,
    probabilities: np.ndarray | None = None,
    fit_duration_seconds: float | None = None,
    dataset_path: str | Path | None = None,
    golden_eval_df: pd.DataFrame | None = None,
    golden_eval_path: str | Path | None = None,
    config: Config | None = None,
    extra_params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    artifact_paths: Sequence[str | Path] | None = None,
    log_topic_info: bool = True,
    log_document_info: bool = True,
    save_model: bool = False,
) -> None:
    """Log params, tags, metrics, and artifacts for a fitted BERTopic model to the active run."""
    if mlflow.active_run() is None:
        raise RuntimeError(
            "No active MLflow run found. Start one with bertopic_mlflow_run() "
            "or mlflow.start_run() before calling log_bertopic_run()."
        )

    resolved_topics = (
        topics if topics is not None else (getattr(topic_model, "topics_", None) or [])
    )
    resolved_golden_df = _resolve_golden_eval_df(
        golden_eval_df=golden_eval_df,
        golden_eval_path=golden_eval_path,
        config=config,
    )

    combined_params: dict[str, Any] = dict(extra_params or {})
    if dataset_path is not None:
        combined_params["dataset_path"] = str(dataset_path)

    params = extract_bertopic_params(topic_model, extra_params=combined_params)
    if params:
        mlflow.log_params(params)

    if tags:
        mlflow.set_tags({str(k): str(v) for k, v in tags.items()})

    mlflow.log_metrics(
        compute_bertopic_metrics(
            topic_model=topic_model,
            topics=resolved_topics,
            probabilities=probabilities,
            fit_duration_seconds=fit_duration_seconds,
            embeddings=embeddings,
            docs=docs,
            golden_eval_df=resolved_golden_df,
        )
    )
    log_bertopic_artifacts(
        topic_model=topic_model,
        docs=docs,
        artifact_paths=artifact_paths,
        log_topic_info=log_topic_info,
        log_document_info=log_document_info,
        save_model=save_model,
    )


def fit_and_log_bertopic(
    topic_model: BERTopic,
    docs: Sequence[str],
    *,
    embeddings: np.ndarray | None = None,
    config: Config | None = None,
    run_name: str | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    dataset_path: str | Path | None = None,
    golden_eval_df: pd.DataFrame | None = None,
    golden_eval_path: str | Path | None = None,
    reduce_topics: bool = True,
    nr_topics: int | str = "auto",
    extra_params: Mapping[str, Any] | None = None,
    tags: Mapping[str, str] | None = None,
    artifact_paths: Sequence[str | Path] | None = None,
    log_topic_info: bool = True,
    log_document_info: bool = True,
    save_model: bool = False,
) -> tuple[BERTopic, list[int], np.ndarray | None, str]:
    """Fit a BERTopic model, optionally auto-reduce topics, and log the run to MLflow."""
    docs_list = list(docs)
    active_run = mlflow.active_run()
    run_ctx = (
        nullcontext(active_run)
        if active_run is not None
        else bertopic_mlflow_run(
            run_name=run_name,
            config=config,
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            tags=tags,
        )
    )

    with run_ctx as run:
        start_time = time.perf_counter()
        resolved_embeddings = (
            np.asarray(embeddings)
            if embeddings is not None
            else (
                np.asarray(topic_model.embedding_model.embed(docs_list))
                if isinstance(getattr(topic_model, "embedding_model", None), BaseEmbedder)
                else None
            )
        )
        topics, probabilities = topic_model.fit_transform(
            docs_list, embeddings=resolved_embeddings
        )
        num_topics_before = len({int(t) for t in topics if int(t) != -1})
        if reduce_topics and topic_model.nr_topics is None and num_topics_before >= 2:
            topic_model.reduce_topics(docs_list, nr_topics=nr_topics)
            topics = topic_model.topics_
            probabilities = topic_model.probabilities_
            num_topics_after = len({int(t) for t in topics if int(t) != -1})
            logger.info(
                "Reduced topics from %d to %d (nr_topics=%r)",
                num_topics_before,
                num_topics_after,
                nr_topics,
            )
        duration = time.perf_counter() - start_time
        log_bertopic_run(
            topic_model=topic_model,
            docs=docs_list,
            embeddings=resolved_embeddings,
            topics=topics,
            probabilities=probabilities,
            fit_duration_seconds=duration,
            dataset_path=dataset_path,
            golden_eval_df=golden_eval_df,
            golden_eval_path=golden_eval_path,
            config=config,
            extra_params=extra_params,
            tags=tags if active_run is not None else None,
            artifact_paths=artifact_paths,
            log_topic_info=log_topic_info,
            log_document_info=log_document_info,
            save_model=save_model,
        )
        return topic_model, list(topics), probabilities, run.info.run_id
