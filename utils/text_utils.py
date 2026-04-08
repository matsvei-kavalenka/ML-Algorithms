import re

import pandas as pd


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")
NON_TEXT_PATTERN = re.compile(r"[^a-zA-Z0-9\s']")
MULTISPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    normalized = text.lower()
    normalized = URL_PATTERN.sub(" ", normalized)
    normalized = MENTION_PATTERN.sub(" ", normalized)
    normalized = HASHTAG_PATTERN.sub(r"\1", normalized)
    normalized = NON_TEXT_PATTERN.sub(" ", normalized)
    normalized = MULTISPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def clean_text_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).map(clean_text)

