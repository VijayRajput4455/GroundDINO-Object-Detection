import torch
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
)

from app.core.config import MODEL_NAME, DEVICE


class GroundingDINOModel:
    """
    Service responsible for loading and managing
    the Grounding DINO PyTorch model and HF AutoProcessor.
    """

    def __init__(self):
        print(f"Loading model: {MODEL_NAME}")
        print(f"Using device: {DEVICE}")

        self.processor = AutoProcessor.from_pretrained(MODEL_NAME)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_NAME)
        self.model.to(DEVICE)
        self.model.eval()

        print("Grounding DINO model loaded successfully.")

    def predict(self, image, text_prompt):
        """
        Run raw inference on PIL image and prompt.
        """
        inputs = self.processor(
            images=image,
            text=text_prompt,
            return_tensors="pt"
        )

        inputs = inputs.to(DEVICE)

        with torch.inference_mode():
            outputs = self.model(**inputs)

        return inputs, outputs

    def get_info(self):
        """
        Return runtime status and device metadata.
        """
        return {
            "model_name": MODEL_NAME,
            "device": DEVICE,
            "cuda_available": torch.cuda.is_available(),
            "status": "ready"
        }
