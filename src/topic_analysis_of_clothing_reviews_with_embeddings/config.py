import os
import dotenv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import mlflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MLFLOW_TRACKING_URI = "http://127.0.0.1:5000/"
DEFAULT_MLFLOW_EXPERIMENT_NAME = "bertopic-clothing-reviews"


def _default_run_name() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _default_mlflow_tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_MLFLOW_TRACKING_URI


def _default_mlflow_experiment_name() -> str:
    return os.getenv("MLFLOW_EXPERIMENT_NAME") or DEFAULT_MLFLOW_EXPERIMENT_NAME

def startup():
    dotenv.load_dotenv()
    mlflow.set_tracking_uri(_default_mlflow_tracking_uri())
    mlflow.set_experiment(_default_mlflow_experiment_name())

@dataclass(frozen=True)
class Config:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    run_name: str = field(default_factory=_default_run_name)
    run_dir: Path = PROJECT_ROOT / "artifacts" / "runs"
    mlflow_tracking_uri: str = field(default_factory=_default_mlflow_tracking_uri)
    mlflow_experiment_name: str = field(default_factory=_default_mlflow_experiment_name)
    mlflow_artifact_location: Path = PROJECT_ROOT / "mlartifacts"

    @property
    def resolved_data_dir(self) -> Path :
        return self.data_dir

    @property
    def resolved_run_dir(self) -> Path :
        return self.run_dir

    @property
    def row_review_ds(self) -> Path:
        return self.data_dir / "raw" / "womens_clothing_e-commerce_reviews.csv"

    @property
    def staging_cleaned_reviews(self) -> Path:
        return self.data_dir / "staging" / "womens_clothing_e-commerce_reviews_cleaned.csv"

    @property
    def staging_review_sentences(self) -> Path:
        return self.data_dir / "staging" / "womens_clothing_e-commerce_review_sentences.csv"

    @property
    def staging_merged_review_column(self) -> Path:
        return self.data_dir / "staging" / "womens_clothing_e-commerce_merged_reviews.csv"

    @property
    def processed_reviews_ds(self) -> Path:
        return self.data_dir / "processed" / "womens_clothing_e-commerce_reviews.csv"

    @property
    def golden_eval_set_path(self) -> Path:
        return self.data_dir / "eval" / "golden_eval_set.csv"

    @property
    def bertopic_model_plots_dir(self) -> Path:
        return self.run_dir / self.run_name / "topics"

    @property
    def topic_model_info(self) -> Path:
        return self.run_dir / self.run_name / "topics" / "topic_info.csv"

    @property
    def document_info_path(self) -> Path:
        return self.run_dir / self.run_name / "topics" / "document_info.csv"

    @property
    def topic_frequency_plot_path(self) -> Path:
        return self.run_dir / self.run_name / "topics" / "topic_frequency.html"

    @property
    def topic_barchart_plot_path(self) -> Path:
        return self.run_dir / self.run_name / "topics" / "topic_barchart.html"

    @property
    def datamap_plot_path(self) -> Path:
        return self.run_dir / self.run_name / "topics" / "document_datamap.html"

    @property
    def documents_plot_path(self) -> Path:
        return self.run_dir / self.run_name / "topics" / "documents.html"

    @property
    def embedding_plot_dir_path(self) -> Path:
        return self.run_dir / self.run_name / "embeddings"
