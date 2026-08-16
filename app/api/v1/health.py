from fastapi import APIRouter, HTTPException, status
from app.schemas.detection import HealthCheckResponse

router = APIRouter(tags=["Health Check"])


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """
    Health check endpoint returning model status and device info.
    """
    from app.main import model_singleton

    if model_singleton is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not initialized"
        )

    info = model_singleton.get_info()
    return HealthCheckResponse(
        status="healthy",
        model_name=info.get("model_name"),
        device=info.get("device"),
        cuda_available=info.get("cuda_available")
    )
