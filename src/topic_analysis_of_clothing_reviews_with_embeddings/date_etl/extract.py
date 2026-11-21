from pathlib import Path

import pandas as pd


def extract(raw_data_path : Path) -> pd.DataFrame:
    """Return the DataFrame from a CSV file (defaults to the processed dataset)."""
    return pd.read_csv(raw_data_path)


