from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
REVIEWS_DATASET_PATH = RAW_DATA_DIR / "womens_clothing_e-commerce_reviews.csv"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PROCESSED_REVIEWS_DATASET_PATH = (
    PROCESSED_DATA_DIR / "womens_clothing_e-commerce_reviews.csv"
)
