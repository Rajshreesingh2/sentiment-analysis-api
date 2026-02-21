import pandas as pd
import re
from typing import List, Tuple


class TextPreprocessor:
    """Clean and prepare text for sentiment analysis."""

    def __init__(self):
        self.max_length = 512

    def clean_text(self, text: str) -> str:
        """Remove noise from text."""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+', '', text)        # Remove URLs
        text = re.sub(r'<.*?>', '', text)                  # Remove HTML tags
        text = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', text)   # Remove special chars
        text = ' '.join(text.split())                      # Remove extra whitespace
        return text

    def prepare_data(
        self, df: pd.DataFrame, text_col: str, label_col: str
    ) -> Tuple[List[str], List[int]]:
        """Prepare dataset for training."""
        texts = df[text_col].apply(self.clean_text).tolist()
        labels = df[label_col].tolist()
        return texts, labels
