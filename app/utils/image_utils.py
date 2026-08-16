import os
from PIL import Image


def load_image(image_path: str) -> Image.Image:
    """
    Load an image from disk into a RGB PIL Image.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    return image


def ensure_directory(directory: str) -> None:
    """
    Create directory if it doesn't exist.
    """
    os.makedirs(directory, exist_ok=True)


def validate_image(image_path: str) -> bool:
    """
    Validate that the file has a supported image extension.
    """
    supported_formats = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    extension = os.path.splitext(image_path)[1].lower()

    if extension not in supported_formats:
        raise ValueError(f"Unsupported image format: {extension}")

    return True
