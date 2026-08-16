# Grounding DINO Zero-Shot Object Detection FastAPI Application

An end-to-end production FastAPI web application for zero-shot object detection using **Grounding DINO** (`IDEA-Research/grounding-dino-tiny`) via Hugging Face Transformers.

Upload images, pass custom text prompts (e.g. `"person, car, dog"`), tune detection thresholds, and view real-time annotated output bounding boxes in an interactive web studio or query via REST API endpoints.

---

## Folder Architecture

```
grounding-dino-project/
│
├── app/
│   ├── __init__.py
│   ├── main.py                       # App factory, lifespan singleton, CORS, router inclusion
│   │
│   ├── core/                         # Core configuration & settings
│   │   ├── __init__.py
│   │   └── config.py                 # Paths, model name, device detection, defaults
│   │
│   ├── schemas/                      # Pydantic models for request/response validation
│   │   ├── __init__.py
│   │   └── detection.py              # DetectionItem, PredictResponse, HealthCheckResponse
│   │
│   ├── services/                     # Business Logic & Machine Learning Services
│   │   ├── __init__.py
│   │   ├── model_service.py          # GroundingDINOModel wrapper & HF loader
│   │   ├── detector_service.py       # GroundingDINODetector post-processing logic
│   │   └── visualization_service.py  # Bounding box rendering & Base64/Bytes exporter
│   │
│   ├── api/                          # REST API Routers & Endpoints
│   │   ├── __init__.py
│   │   ├── router.py                 # Aggregates all routers under /api/v1
│   │   └── v1/
│   │       ├── __init__.py
│   │       ├── health.py             # GET /health
│   │       ├── predict.py            # POST /api/v1/predict & /api/v1/predict/image
│   │       └── web.py                # GET / (Web UI Studio)
│   │
│   ├── utils/                        # Helper utilities
│   │   ├── __init__.py
│   │   └── image_utils.py            # Image file loading and format validation
│   │
│   └── templates/                    # Front-end templates
│       └── index.html                # Dark glassmorphism Web Studio
│
├── input/                            # Sample input images
├── output/                           # Saved prediction outputs
├── models/                           # Saved model weights
├── tests/                            # Pytest test suite
│   ├── test_api.py
│   └── test_detector.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Features

- **Interactive Web Studio (`GET /`)**: Dark glassmorphism UI with drag-and-drop image upload, preset prompt chips, threshold sliders, visual overlay preview, and JSON inspection.
- **FastAPI Lifespan Model Management**: Grounding DINO PyTorch model is loaded once on application startup as a singleton for fast per-request inference.
- **Non-blocking Concurrency**: Model inference runs in threadpools (`run_in_threadpool`) so event loop remains responsive.
- **REST API Endpoints**:
  - `POST /api/v1/predict`: Accepts image upload & prompt, returns JSON with bounding boxes + Base64 annotated image.
  - `POST /api/v1/predict/image`: Accepts image upload & prompt, returns annotated JPEG directly.
  - `GET /health`: Health status & device metadata (CPU/GPU).
- **Docker Support**: Containerized deployment with `Dockerfile` and `docker-compose.yml`.

---

## Installation & Running

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch FastAPI Web Server**:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
   - Web Studio: **`http://localhost:8000`**
   - OpenAPI Docs: **`http://localhost:8000/docs`**

3. **Docker Deployment**:
   ```bash
   docker-compose up --build
   ```

---

## Testing

Run unit tests using `pytest`:
```bash
pytest -o pythonpath=. tests/
```
