import os
import pytest

from app.core.config import INPUT_DIR
from app.services.detector_service import GroundingDINODetector
from app.utils.image_utils import validate_image


def test_prompt_formatting():
    detector = object.__new__(GroundingDINODetector)
    result = detector._prepare_prompt("person, car, dog")
    assert result == "person. car. dog."


def test_prompt_lowercase():
    detector = object.__new__(GroundingDINODetector)
    result = detector._prepare_prompt("Person, CAR, DOG")
    assert result == "person. car. dog."


def test_empty_prompt():
    detector = object.__new__(GroundingDINODetector)
    with pytest.raises(ValueError):
        detector._prepare_prompt("")


def test_image_validation():
    test_image = os.path.join(INPUT_DIR, "test.jpg")
    assert validate_image(test_image)


def test_invalid_image_format():
    with pytest.raises(ValueError):
        validate_image("test.txt")