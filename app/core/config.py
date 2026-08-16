import os
import torch

# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ---------------------------------------------------------
# Model configuration
# ---------------------------------------------------------
MODEL_NAME = os.getenv(
    "GROUNDING_DINO_MODEL",
    "IDEA-Research/grounding-dino-tiny"
)

# ---------------------------------------------------------
# Device configuration
# ---------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------
# Detection configuration
# ---------------------------------------------------------
BOX_THRESHOLD = float(os.getenv("BOX_THRESHOLD", "0.35"))
TEXT_THRESHOLD = float(os.getenv("TEXT_THRESHOLD", "0.25"))

# ---------------------------------------------------------
# Default files
# ---------------------------------------------------------
DEFAULT_INPUT_IMAGE = os.path.join(INPUT_DIR, "test.png")
DEFAULT_OUTPUT_IMAGE = os.path.join(OUTPUT_DIR, "detected.jpg")

# ---------------------------------------------------------
# API configuration
# ---------------------------------------------------------
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
