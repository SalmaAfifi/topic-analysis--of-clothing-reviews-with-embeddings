from pathlib import Path

import pandas as pd


def load_to_cv(cvs_path: Path, df: pd.DataFrame, ) -> None:
    """Write a DataFrame to a CSV file, creating parent directories if needed."""
    cvs_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cvs_path, index=False)

def load_review_sentence_to_list(df: pd.DataFrame) -> list[str]:
    """Load cleaned sentence chunks from the processed dataset."""
    return df["sentence"].tolist()