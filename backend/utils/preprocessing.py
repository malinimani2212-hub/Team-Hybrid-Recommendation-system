import re
from typing import List


def clean_tags(raw: str) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.lower()
    text = re.sub(r"[-_,]+", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def build_metadata(title: str, description: str, tags: str) -> str:
    cleaned_tags = clean_tags(tags)
    metadata = f"{title or ''} {description or ''} {cleaned_tags} {cleaned_tags}"
    return re.sub(r"\s+", " ", metadata).strip()


def normalize_text_columns(df, columns: List[str]):
    for col in columns:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
    return df
