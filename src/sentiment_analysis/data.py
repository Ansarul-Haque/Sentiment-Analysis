import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import re


def load_data(csv_path: str) -> pd.DataFrame:
    """Load IMDB review dataset from a CSV file."""
    return pd.read_csv(csv_path)


def preprocess_text(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess text data for sentiment classification."""
    df = df.copy()
    df = df.dropna(subset=["review", "sentiment"])

    stop_words = set(ENGLISH_STOP_WORDS)

    def clean_text(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        tokens = text.split()
        tokens = [token for token in tokens if token not in stop_words]
        return " ".join(tokens)

    df["review"] = df["review"].apply(clean_text)
    return df
