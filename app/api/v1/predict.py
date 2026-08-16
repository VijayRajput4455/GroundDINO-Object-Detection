import io
import time
from PIL import Image
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from app.core.config import BOX_THRESHOLD, TEXT_THRESHOLD
from app.schemas.detection import PredictResponse
from app.services.visualization_service import draw_detections_to_bytes

router = APIRouter(prefix="/api/v1", tags=["Detection Prediction"])


def get_detector_instance():
    from app.main import get_detector
    return get_detector()


@router.post("/predict", response_model=PredictResponse)
async def predict_objects(
    file: UploadFile = File(..., description="Input image file"),
    prompt: str = Form(..., description="Detection prompt (e.g. 'person, car, dog')"),
    box_threshold: float = Form(
        BOX_THRESHOLD,
        description="Bounding box score threshold (0.1 - 0.9)"
    ),
    text_threshold: float = Form(
        TEXT_THRESHOLD,
        description="Text score threshold (0.1 - 0.9)"
    ),
):
    """
    Detect objects in an uploaded image based on a text prompt.
    Returns structured JSON with detection details and a Base64-encoded annotated image.
    """
    if not prompt or not prompt.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text prompt cannot be empty."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image file: {str(e)}"
        )

    detector = get_detector_instance()
    start_time = time.time()

    try:
        detections = await run_in_threadpool(
            detector.detect,
            image=image,
            text_prompt=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

        _, base64_image = await run_in_threadpool(
            draw_detections_to_bytes,
            image=image,
            detections=detections,
            image_format="JPEG",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )

    inference_ms = round((time.time() - start_time) * 1000, 2)

    return PredictResponse(
        status="success",
        count=len(detections),
        prompt=prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        inference_ms=inference_ms,
        detections=detections,
        annotated_image=base64_image,
    )


@router.post("/predict/image")
async def predict_objects_image(
    file: UploadFile = File(..., description="Input image file"),
    prompt: str = Form(..., description="Detection prompt (e.g. 'person, car, dog')"),
    box_threshold: float = Form(
        BOX_THRESHOLD,
        description="Bounding box score threshold"
    ),
    text_threshold: float = Form(
        TEXT_THRESHOLD,
        description="Text score threshold"
    ),
):
    """
    Detect objects and return the rendered annotated JPEG image directly.
    """
    if not prompt or not prompt.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text prompt cannot be empty."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image file: {str(e)}"
        )

    detector = get_detector_instance()

    try:
        detections = await run_in_threadpool(
            detector.detect,
            image=image,
            text_prompt=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

        image_bytes, _ = await run_in_threadpool(
            draw_detections_to_bytes,
            image=image,
            detections=detections,
            image_format="JPEG",
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}"
        )

    return Response(content=image_bytes, media_type="image/jpeg")
