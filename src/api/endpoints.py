from fastapi import APIRouter, HTTPException
from src.api.models import (
    PredictRequest, PredictResponse,
    BatchRequest, BatchResponse,
    HealthResponse,
)
from src.services.prediction import prediction_service
from src.core.config import settings
from src.core.logging import logger

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """Check API and model status."""
    return HealthResponse(
        status="healthy",
        model_type=settings.MODEL_TYPE,
        version=settings.VERSION,
        cache_available=prediction_service.cache is not None,
    )


@router.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict(request: PredictRequest):
    """
    Predict sentiment for a single piece of text.

    Returns **positive** or **negative** with confidence scores.
    """
    try:
        result = prediction_service.predict_single(request.text)
        logger.info(f"Predicted '{result['sentiment']}' for text: {request.text[:60]}...")
        return PredictResponse(**result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/batch", response_model=BatchResponse, tags=["Prediction"])
def batch_predict(request: BatchRequest):
    """
    Predict sentiment for a batch of texts (max 100).
    """
    try:
        results = prediction_service.predict_batch(request.texts)
        logger.info(f"Batch prediction: {len(results)} texts processed.")
        return BatchResponse(
            results=[PredictResponse(**r) for r in results],
            total=len(results),
        )
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")
