from pathlib import Path
import re

import pandas as pd

GARMENT_WORDS = [
    "dress", "dresses", "gown", "gowns",
    "shirt", "shirts", "t-shirt", "tshirt", "tee", "tees",
    "top", "tops", "blouse", "blouses", "tunic", "tunics", "tank", "tanks", "cami", "camisole",
    "skirt", "skirts",
    "pant", "pants", "jean", "jeans", "trouser", "trousers", "legging", "leggings", "short", "shorts",
    "jumpsuit", "jumpsuits", "romper", "rompers",
    "sweater", "sweaters", "cardigan", "cardigans", "pullover", "pullovers", "knit", "knits",
    "jacket", "jackets", "coat", "coats", "vest", "vests", "blazer", "blazers",
    "suit", "suits", "swimsuit", "swimsuits", "bathing suit", "bikini",
    "bra", "underwear", "sleepwear", "pajama", "pajamas",
    "retailer",
]

GARMENT_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in sorted(GARMENT_WORDS, key=len, reverse=True)) + r")\b",
    flags=re.IGNORECASE,
)

def merge_review_title_with_review_body(data : pd.DataFrame) -> pd.DataFrame:
    """Read the raw CSV file and merge 'Title' and 'Review Text' into a single
    'review' column.
    """
    data["review"] = (
        data["Title"].fillna("") + " " + data["Review Text"].fillna("")
    ).str.strip()
    df = data.drop(columns=["Title", "Review Text"])
    return df

def _remove_item_names(text: str) -> str:
    """Remove clothing item names from a review string and normalize whitespace."""
    cleaned = GARMENT_PATTERN.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def chunk_review_into_sentences(df: pd.DataFrame) -> pd.DataFrame:
    """Split each review into cleaned sentence chunks and keep a mapping to Review ID."""
    rows: list[dict[str, int | str]] = []
    for _, row in df.dropna(subset=["review"]).iterrows():
        rev_id = int(row["Review ID"])
        raw_sentences = re.split(r"[.!?]+", str(row["review"]))
        for sent in raw_sentences:
            cleaned = _remove_item_names(sent)
            if cleaned:
                rows.append({"Review ID": rev_id, "sentence": cleaned})

    return pd.DataFrame(rows)


def clear_reviews_from_item_names(data: pd.DataFrame) -> pd.DataFrame:
    """remove garment names from review"""
    data["review"] = data["review"].map(_remove_item_names)
    return data[data["review"] != ""].reset_index(drop=True)






