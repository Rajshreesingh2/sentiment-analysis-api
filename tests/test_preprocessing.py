import pytest
import pandas as pd
from src.data.preprocessing import TextPreprocessor


@pytest.fixture
def preprocessor():
    return TextPreprocessor()


def test_clean_text_lowercase(preprocessor):
    assert preprocessor.clean_text("HELLO WORLD") == "hello world"


def test_clean_text_removes_urls(preprocessor):
    result = preprocessor.clean_text("Check this out https://example.com today")
    assert "https" not in result
    assert "example.com" not in result


def test_clean_text_removes_html(preprocessor):
    result = preprocessor.clean_text("This is <b>bold</b> text.")
    assert "<b>" not in result
    assert "bold" in result


def test_clean_text_removes_extra_whitespace(preprocessor):
    result = preprocessor.clean_text("  too   many   spaces  ")
    assert result == "too many spaces"


def test_prepare_data(preprocessor):
    df = pd.DataFrame({"review": ["Great movie!", "Bad movie."], "sentiment": [1, 0]})
    texts, labels = preprocessor.prepare_data(df, text_col="review", label_col="sentiment")
    assert len(texts) == 2
    assert len(labels) == 2
    assert labels == [1, 0]
    assert all(isinstance(t, str) for t in texts)
