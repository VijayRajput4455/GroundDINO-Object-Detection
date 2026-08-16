from fastapi import APIRouter
from app.api.v1.web import router as web_router
from app.api.v1.health import router as health_router
from app.api.v1.predict import router as predict_router

api_router = APIRouter()

# Include web interface and API routers
api_router.include_router(web_router)
api_router.include_router(health_router)
api_router.include_router(predict_router)
