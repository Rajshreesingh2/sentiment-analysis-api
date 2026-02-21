from typing import List
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib


class BaselineModel:
    """Simple TF-IDF + Logistic Regression baseline."""

    def __init__(self, max_features: int = 5000):
        self.vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        self.model = LogisticRegression(max_iter=1000, C=1.0)

    def train(self, texts: List[str], labels: List[int]):
        """Train the baseline model."""
        X = self.vectorizer.fit_transform(texts)
        self.model.fit(X, labels)
        print("Baseline model trained.")

    def predict(self, texts: List[str]) -> List[int]:
        """Predict sentiment labels."""
        X = self.vectorizer.transform(texts)
        return self.model.predict(X).tolist()

    def predict_proba(self, texts: List[str]) -> List[dict]:
        """Predict with confidence scores."""
        X = self.vectorizer.transform(texts)
        proba = self.model.predict_proba(X)
        return [
            {
                "sentiment": "positive" if p[1] > p[0] else "negative",
                "confidence": float(max(p[0], p[1])),
                "positive_probability": float(p[1]),
                "negative_probability": float(p[0]),
            }
            for p in proba
        ]

    def evaluate(self, texts: List[str], labels: List[int]):
        """Print evaluation metrics."""
        predictions = self.predict(texts)
        print(classification_report(labels, predictions, target_names=["negative", "positive"]))
        print("Confusion Matrix:")
        print(confusion_matrix(labels, predictions))

    def save(self, path: str):
        """Save model artifacts."""
        joblib.dump({"vectorizer": self.vectorizer, "model": self.model}, path)
        print(f"Baseline model saved to {path}")

    def load(self, path: str):
        """Load model artifacts."""
        artifacts = joblib.load(path)
        self.vectorizer = artifacts["vectorizer"]
        self.model = artifacts["model"]
        print(f"Baseline model loaded from {path}")
