from pydantic import BaseModel, field_validator
from typing import List, Optional
from src.core.config import settings


class PredictRequest(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("Text must not be empty.")
        if len(v) > settings.MAX_TEXT_LENGTH:
            raise ValueError(f"Text exceeds max length of {settings.MAX_TEXT_LENGTH} characters.")
        return v


class PredictResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    positive_probability: float
    negative_probability: float
    cached: bool = False


class BatchRequest(BaseModel):
    texts: List[str]

    @field_validator("texts")
    @classmethod
    def validate_batch(cls, v):
        if not v:
            raise ValueError("Texts list must not be empty.")
        if len(v) > settings.MAX_BATCH_SIZE:
            raise ValueError(f"Batch size exceeds maximum of {settings.MAX_BATCH_SIZE}.")
        return [t.strip() for t in v if t.strip()]


class BatchResponse(BaseModel):
    results: List[PredictResponse]
    total: int


class HealthResponse(BaseModel):
    status: str
    model_type: str
    version: str
    cache_available: bool
