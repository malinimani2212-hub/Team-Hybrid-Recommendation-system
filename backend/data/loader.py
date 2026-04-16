import os
import re
import pandas as pd

# Path setup relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MOVIES_CSV = os.path.join(BASE_DIR, "movies.csv")
PRODUCTS_CSV = os.path.join(BASE_DIR, "education_products.csv")
INTERACTIONS_CSV = os.path.join(BASE_DIR, "interactions.csv")

def _clean_tags(raw: str) -> str:
    """
    Normalise a raw tags string:
    • lower-case everything
    • replace hyphens / underscores / commas with spaces
    • strip extra whitespace
    • remove non-alphanumeric characters (except spaces)
    """
    if not isinstance(raw, str):
        return ""
    raw = raw.lower()
    raw = re.sub(r"[-_,]+", " ", raw)        # separators → space
    raw = re.sub(r"[^a-z0-9 ]+", "", raw)    # drop punctuation
    raw = re.sub(r"\s+", " ", raw).strip()   # collapse spaces
    return raw

def _build_metadata(df: pd.DataFrame, desc_col: str, tags_col: str) -> pd.Series:
    """
    Combine description and cleaned tags into a single metadata string.
    Tags are repeated twice to give them slightly more weight in TF-IDF.
    """
    cleaned_tags = df[tags_col].apply(_clean_tags)
    metadata = (
        df[desc_col].str.lower().fillna("") + " "
        + cleaned_tags + " "
        + cleaned_tags
    )
    return metadata.str.strip()

def load_and_preprocess():
    """
    Load all three CSVs, clean and enrich movies & education_products
    with a combined `metadata` column.
    """
    movies = pd.read_csv(MOVIES_CSV)
    products = pd.read_csv(PRODUCTS_CSV)
    interactions = pd.read_csv(INTERACTIONS_CSV)

    # Strip whitespace
    str_cols_m = ["title", "description", "tags"]
    str_cols_p = ["title", "description", "tags"]
    movies[str_cols_m] = movies[str_cols_m].apply(lambda s: s.str.strip())
    products[str_cols_p] = products[str_cols_p].apply(lambda s: s.str.strip())

    # Build metadata
    movies["metadata"]   = _build_metadata(movies,   "description", "tags")
    products["metadata"] = _build_metadata(products, "description", "tags")

    return movies, products, interactions
