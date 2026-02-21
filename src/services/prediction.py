import hashlib
import json
from typing import List, Optional

from src.core.config import settings
from src.core.logging import logger


class PredictionService:
    """Handles model loading, caching, and prediction."""

    def __init__(self):
        self.model = None
        self.cache = None
        self._load_model()
        self._setup_cache()

    # ── Model Loading ──────────────────────────────────────────────────────────

    def _load_model(self):
        """Load the configured model."""
        try:
            if settings.MODEL_TYPE == "bert":
                from src.models.bert_model import SentimentBERT
                self.model = SentimentBERT()
                self.model.load(settings.MODEL_PATH)
            else:
                from src.models.baseline import BaselineModel
                self.model = BaselineModel()
                self.model.load(settings.MODEL_PATH)
            logger.info(f"Loaded {settings.MODEL_TYPE} model from {settings.MODEL_PATH}")
        except Exception as e:
            logger.warning(f"Could not load model: {e}. Predictions will fail until model is available.")

    # ── Cache ──────────────────────────────────────────────────────────────────

    def _setup_cache(self):
        """Connect to Redis cache (optional)."""
        try:
            import redis
            self.cache = redis.Redis(
                host=settings.REDIS_HOST,
                port=settings.REDIS_PORT,
                decode_responses=True,
            )
            self.cache.ping()
            logger.info("Redis cache connected.")
        except Exception:
            logger.warning("Redis not available — caching disabled.")
            self.cache = None

    def _cache_key(self, text: str) -> str:
        return f"sentiment:{hashlib.md5(text.encode()).hexdigest()}"

    def _get_cached(self, text: str) -> Optional[dict]:
        if not self.cache:
            return None
        try:
            value = self.cache.get(self._cache_key(text))
            return json.loads(value) if value else None
        except Exception:
            return None

    def _set_cached(self, text: str, result: dict):
        if not self.cache:
            return
        try:
            self.cache.setex(self._cache_key(text), settings.CACHE_TTL, json.dumps(result))
        except Exception:
            pass

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict_single(self, text: str) -> dict:
        """Predict sentiment for a single text, using cache if available."""
        cached = self._get_cached(text)
        if cached:
            logger.info("Cache hit.")
            return {**cached, "cached": True}

        result = self.model.predict([text])[0]
        result["text"] = text
        result["cached"] = False
        self._set_cached(text, result)
        return result

    def predict_batch(self, texts: List[str]) -> List[dict]:
        """Predict sentiment for a list of texts."""
        results = []
        uncached_texts, uncached_indices = [], []

        for i, text in enumerate(texts):
            cached = self._get_cached(text)
            if cached:
                results.append({**cached, "cached": True})
            else:
                results.append(None)
                uncached_texts.append(text)
                uncached_indices.append(i)

        if uncached_texts:
            predictions = self.model.predict(uncached_texts)
            for i, pred in zip(uncached_indices, predictions):
                pred["text"] = texts[i]
                pred["cached"] = False
                self._set_cached(texts[i], pred)
                results[i] = pred

        return results


# Singleton instance
prediction_service = PredictionService()
