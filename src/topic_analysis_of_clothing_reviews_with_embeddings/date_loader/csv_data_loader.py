from pathlib import Path

import pandas as pd

from topic_analysis_of_clothing_reviews_with_embeddings.config import (
    PROCESSED_REVIEWS_DATASET_PATH,
    REVIEWS_DATASET_PATH,
)


def extract(csv_path: str | Path = PROCESSED_REVIEWS_DATASET_PATH) -> pd.DataFrame:
    """Return the DataFrame from the processed CSV file."""
    return pd.read_csv(csv_path)


def transform(csv_path: str | Path = REVIEWS_DATASET_PATH) -> pd.DataFrame:
    """Read the raw CSV file and merge 'Title' and 'Review Text' into a single
    'review' column.
    """
    df = pd.read_csv(csv_path)
    df["review"] = (
        df["Title"].fillna("") + " " + df["Review Text"].fillna("")
    ).str.strip()
    df = df.drop(columns=["Title", "Review Text"])
    return df


def load(
    df: pd.DataFrame, output_csv_path: str | Path = PROCESSED_REVIEWS_DATASET_PATH
) -> None:
    """Write the transformed DataFrame to the CSV file under data/processed."""
    Path(output_csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv_path, index=False)
