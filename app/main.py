from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from app.api.router import api_router
from app.core.config import API_HOST, API_PORT
from app.services.model_service import GroundingDINOModel
from app.services.detector_service import GroundingDINODetector

# Singletons for shared model & detector instances
model_singleton: GroundingDINOModel | None = None
detector_singleton: GroundingDINODetector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI Lifespan context manager.
    Loads Grounding DINO PyTorch model once on startup.
    """
    global model_singleton, detector_singleton
    print("=" * 60)
    print("Starting FastAPI Grounding DINO Application")
    print("=" * 60)
    try:
        model_singleton = GroundingDINOModel()
        detector_singleton = GroundingDINODetector(model=model_singleton)
        print("Model initialized successfully.")
    except Exception as e:
        print(f"Error loading Grounding DINO model: {e}")
        raise e

    yield

    print("Shutting down FastAPI Grounding DINO Application...")


def create_app() -> FastAPI:
    """
    Application factory creating FastAPI app instance.
    """
    app = FastAPI(
        title="Grounding DINO Object Detection API",
        description="End-to-End Zero-Shot Object Detection API powered by Grounding DINO & Hugging Face Transformers.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include aggregated API routers
    app.include_router(api_router)

    return app


app = create_app()


def get_detector() -> GroundingDINODetector:
    """
    Dependency helper retrieving the singleton detector instance.
    """
    global detector_singleton
    if detector_singleton is None:
        model = GroundingDINOModel()
        detector_singleton = GroundingDINODetector(model=model)
    return detector_singleton


if __name__ == "__main__":
    uvicorn.run("app.main:app", host=API_HOST, port=API_PORT, reload=False)