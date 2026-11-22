from datetime import datetime
from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    project_root: Path = PROJECT_ROOT
    data_dir : Path = (PROJECT_ROOT / "data")
    run_name : str = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir : Path = (PROJECT_ROOT / "artifacts" / "runs")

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
    def topic_frequency_plot_path(self) -> Path:
        return self.run_dir / self.run_name / "topics" /"topic_frequency.html"

    @property
    def datamap_plot_path(self) -> Path:
        return self.run_dir / self.run_name / "topics" /"document_datamap.html"

    @property
    def embedding_plot_dir_path(self) -> Path:
        return self.run_dir / self.run_name / "embeddings"