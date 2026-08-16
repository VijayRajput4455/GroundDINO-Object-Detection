from PIL import Image
from app.services.model_service import GroundingDINOModel
from app.core.config import BOX_THRESHOLD, TEXT_THRESHOLD


class GroundingDINODetector:
    """
    High-level Object Detection Service using Grounding DINO.
    """

    def __init__(
        self,
        model=None,
        box_threshold=BOX_THRESHOLD,
        text_threshold=TEXT_THRESHOLD
    ):
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.model = model if model is not None else GroundingDINOModel()

    def detect(
        self,
        image,
        text_prompt,
        box_threshold=None,
        text_threshold=None
    ):
        """
        Detect objects in an image matching a text prompt.
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        b_thresh = box_threshold if box_threshold is not None else self.box_threshold
        t_thresh = text_threshold if text_threshold is not None else self.text_threshold

        text_prompt = self._prepare_prompt(text_prompt)

        inputs, outputs = self.model.predict(
            image=image,
            text_prompt=text_prompt
        )

        results = self.model.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=b_thresh,
            text_threshold=t_thresh,
            target_sizes=[(image.height, image.width)]
        )

        result = results[0]
        detections = []

        boxes = result["boxes"]
        scores = result["scores"]
        labels = result["text_labels"]

        for box, score, label in zip(boxes, scores, labels):
            box_coords = [round(float(v), 2) for v in box.tolist()]
            score_val = round(float(score.item()), 4)

            detections.append({
                "label": label,
                "score": score_val,
                "box": box_coords
            })

        return detections

    @staticmethod
    def _prepare_prompt(text_prompt):
        """
        Format user prompt into Grounding DINO period-separated format.
        """
        text_prompt = text_prompt.strip()

        if not text_prompt:
            raise ValueError("Text prompt cannot be empty.")

        if "," in text_prompt:
            labels = [
                item.strip()
                for item in text_prompt.split(",")
                if item.strip()
            ]
            text_prompt = ". ".join(labels)

        text_prompt = text_prompt.lower()

        if not text_prompt.endswith("."):
            text_prompt += "."

        return text_prompt
