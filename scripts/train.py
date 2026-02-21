"""
Train the sentiment analysis model.

Usage:
    python scripts/train.py --model baseline     # Fast baseline (TF-IDF + LR)
    python scripts/train.py --model bert         # Fine-tune DistilBERT (needs GPU)
    python scripts/train.py --model baseline --dataset imdb
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import DataLoader
from src.data.preprocessing import TextPreprocessor


def train_baseline(train_df, val_df, test_df):
    from src.models.baseline import BaselineModel

    preprocessor = TextPreprocessor()
    train_texts, train_labels = preprocessor.prepare_data(train_df, "text", "label")
    val_texts, val_labels = preprocessor.prepare_data(val_df, "text", "label")
    test_texts, test_labels = preprocessor.prepare_data(test_df, "text", "label")

    model = BaselineModel(max_features=10000)
    model.train(train_texts, train_labels)

    print("\n=== Validation Results ===")
    model.evaluate(val_texts, val_labels)
    print("\n=== Test Results ===")
    model.evaluate(test_texts, test_labels)

    model.save("models/baseline_model.pkl")
    print("Done! Baseline model saved.")


def train_bert(train_df, val_df, test_df):
    from src.models.bert_model import SentimentBERT
    from src.data.preprocessing import TextPreprocessor

    preprocessor = TextPreprocessor()
    train_texts, train_labels = preprocessor.prepare_data(train_df, "text", "label")
    val_texts, val_labels = preprocessor.prepare_data(val_df, "text", "label")

    model = SentimentBERT()
    train_dataset = model.prepare_dataset(train_texts, train_labels)
    val_dataset = model.prepare_dataset(val_texts, val_labels)

    model.train(train_dataset, val_dataset, output_dir="models/bert")
    print("Done! BERT model saved.")


def main():
    parser = argparse.ArgumentParser(description="Train sentiment model")
    parser.add_argument("--model", choices=["baseline", "bert"], default="baseline")
    parser.add_argument("--dataset", choices=["imdb", "csv"], default="imdb")
    parser.add_argument("--csv_file", type=str, default=None, help="CSV filename in data/raw/")
    args = parser.parse_args()

    loader = DataLoader()
    if args.dataset == "imdb":
        print("Loading IMDB dataset...")
        df = loader.load_imdb()
    else:
        if not args.csv_file:
            raise ValueError("--csv_file required when using --dataset csv")
        df = loader.load_csv(args.csv_file)

    train_df, val_df, test_df = loader.split(df)

    if args.model == "baseline":
        train_baseline(train_df, val_df, test_df)
    else:
        train_bert(train_df, val_df, test_df)


if __name__ == "__main__":
    main()
