# topic-analysis--of-clothing-reviews-with-embeddings

Topic modeling and embedding analysis of women's clothing e-commerce reviews using BERTopic, OpenAI/SentenceTransformer embeddings, and MLflow experiment tracking.

## MLflow Tracking for BERTopic Runs

Every BERTopic run executed through `bertopic_model.py` (`main()` or `build_topic_model()`) or `fit_and_log_bertopic()` is automatically logged to MLflow:

- **Parameters**: BERTopic settings plus sub-model types and hyperparameters (`embedding_model`, `umap_model`, `hdbscan_model`, `vectorizer_model`, `ctfidf_model`, `representation_model`) with sensitive keys (`api_key`, `client`, `token`, `secret`) excluded.
- **Metrics**: `num_documents`, `num_topics`, `num_outliers`, `outlier_ratio`, topic size statistics (`largest_topic_size`, `smallest_topic_size`, `mean_topic_size`, `median_topic_size`), `topic_diversity`, `mean_topic_probability` (when available), and `fit_duration_seconds`.
- **Artifacts**: `topics/topic_info.csv`, `topics/topic_info_table.json`, `topics/document_info.csv`, `topics/topic_summary.json`, interactive HTML visualizations (`topics/document_datamap.html`, `topics/documents.html`, `topics/topic_barchart.html`), and optionally the serialized BERTopic model (`save_model=True`).

### Viewing Runs in the MLflow UI

By default, runs are tracked in a local SQLite database (`mlflow.db`) with artifacts in `mlartifacts/` at the repository root. Launch the UI with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Custom Tracking Server / Experiment Name

Set `MLFLOW_TRACKING_URI` and/or `MLFLOW_EXPERIMENT_NAME` in `.env` (see `.env.example`) or pass them via `Config`:

```python
from topic_analysis_of_clothing_reviews_with_embeddings.config import Config
from topic_analysis_of_clothing_reviews_with_embeddings.topic_modeling.bertopic_model import main

config = Config(
    run_name="openai_kmeans_20",
    mlflow_experiment_name="bertopic-clothing-reviews",
)
main(config=config)
```
