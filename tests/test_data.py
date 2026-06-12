import pandas as pd
from sentiment_analysis.data import preprocess_text


def test_preprocess_text_removes_missing_values():
    df = pd.DataFrame({"review": ["Good movie", None], "sentiment": ["positive", "negative"]})
    result = preprocess_text(df)

    assert result.shape[0] == 1
    assert result["review"].iloc[0] == "good movie"
