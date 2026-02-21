import pandas as pd
from pathlib import Path
from typing import Tuple
from sklearn.model_selection import train_test_split


class DataLoader:
    """Load and split datasets for sentiment analysis."""

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)

    def load_imdb(self) -> pd.DataFrame:
        """Load IMDB dataset (download with: pip install datasets)."""
        from datasets import load_dataset
        dataset = load_dataset("imdb")
        train_df = pd.DataFrame(dataset["train"])
        test_df = pd.DataFrame(dataset["test"])
        return pd.concat([train_df, test_df], ignore_index=True)

    def load_csv(self, filename: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
        """Load from a local CSV file."""
        path = self.data_dir / filename
        df = pd.read_csv(path)
        # Standardize column names
        df = df.rename(columns={text_col: "text", label_col: "label"})
        return df[["text", "label"]]

    def split(
        self, df: pd.DataFrame, test_size: float = 0.1, val_size: float = 0.1, seed: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train / val / test sets."""
        train_val, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=df["label"])
        val_ratio = val_size / (1 - test_size)
        train, val = train_test_split(train_val, test_size=val_ratio, random_state=seed, stratify=train_val["label"])
        print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
        return train, val, test
