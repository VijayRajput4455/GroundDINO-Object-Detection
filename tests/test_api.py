import io
from unittest.mock import MagicMock, patch
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_root_endpoint_returns_html(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Grounding DINO" in response.text


def test_predict_validation_empty_prompt(client):
    # Create dummy image in memory
    img = Image.new("RGB", (100, 100), color="red")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/api/v1/predict",
        files={"file": ("test.jpg", buf, "image/jpeg")},
        data={"prompt": "", "box_threshold": 0.35, "text_threshold": 0.25}
    )

    assert response.status_code in (400, 422)



def test_predict_validation_invalid_file(client):
    response = client.post(
        "/api/v1/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
        data={"prompt": "cat, dog", "box_threshold": 0.35, "text_threshold": 0.25}
    )

    assert response.status_code == 400
    assert "invalid image file" in response.json()["detail"].lower()


@patch("app.main.get_detector")
def test_predict_successful_mock(mock_get_detector, client):
    mock_detector = MagicMock()
    mock_detector.detect.return_value = [
        {"label": "dog", "score": 0.88, "box": [10.0, 20.0, 50.0, 60.0]}
    ]
    mock_get_detector.return_value = mock_detector

    img = Image.new("RGB", (100, 100), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/api/v1/predict",
        files={"file": ("test.jpg", buf, "image/jpeg")},
        data={"prompt": "dog", "box_threshold": 0.35, "text_threshold": 0.25}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["count"] == 1
    assert data["detections"][0]["label"] == "dog"
    assert "annotated_image" in data
