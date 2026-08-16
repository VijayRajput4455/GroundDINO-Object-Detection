from typing import List, Optional
from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    label: str = Field(..., description="Detected object label")
    score: float = Field(..., description="Detection confidence score")
    box: List[float] = Field(..., description="Bounding box coordinates [x1, y1, x2, y2]")


class PredictResponse(BaseModel):
    status: str = Field("success", description="Prediction status")
    count: int = Field(..., description="Total objects detected")
    prompt: str = Field(..., description="Original detection prompt")
    box_threshold: float = Field(..., description="Applied box threshold")
    text_threshold: float = Field(..., description="Applied text threshold")
    inference_ms: float = Field(..., description="Inference time in milliseconds")
    detections: List[DetectionItem] = Field(..., description="List of detected objects")
    annotated_image: str = Field(..., description="Base64-encoded annotated JPEG image")


class HealthCheckResponse(BaseModel):
    status: str = Field(..., description="Health status")
    model_name: Optional[str] = Field(None, description="Model identifier")
    device: Optional[str] = Field(None, description="PyTorch device (cpu/cuda)")
    cuda_available: Optional[bool] = Field(None, description="CUDA availability flag")
