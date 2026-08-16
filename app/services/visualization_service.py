import base64
import io
from PIL import Image, ImageDraw, ImageFont

COLORS = [
    "#FF3838", "#2C69D1", "#FF9F1C", "#2EC4B6", "#E71D36",
    "#7209B7", "#4CC9F0", "#4361EE", "#F72585", "#10B981"
]


def render_detections(image, detections):
    """
    Render bounding boxes and text labels on a copy of the input PIL image.
    """
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    else:
        image = image.convert("RGB")

    annotated_image = image.copy()
    draw = ImageDraw.Draw(annotated_image)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    label_color_map = {}
    color_index = 0

    for detection in detections:
        label = detection["label"]
        score = detection["score"]
        x1, y1, x2, y2 = detection["box"]

        if label not in label_color_map:
            label_color_map[label] = COLORS[color_index % len(COLORS)]
            color_index += 1

        box_color = label_color_map[label]

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=3)

        text = f"{label} ({score:.2f})"
        bbox = draw.textbbox((x1, y1), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        text_y1 = max(0, y1 - text_height - 6)
        text_y2 = text_y1 + text_height + 4

        draw.rectangle(
            [x1, text_y1, x1 + text_width + 10, text_y2],
            fill=box_color
        )

        draw.text(
            (x1 + 5, text_y1 + 2),
            text,
            fill="white",
            font=font
        )

    return annotated_image


def draw_detections(image, detections, output_path):
    """
    Draw bounding boxes on image and save to file path.
    """
    annotated_image = render_detections(image, detections)
    annotated_image.save(output_path)
    return output_path


def draw_detections_to_bytes(image, detections, image_format="JPEG"):
    """
    Draw bounding boxes on image and return raw bytes and base64 string.
    """
    annotated_image = render_detections(image, detections)

    buffer = io.BytesIO()
    annotated_image.save(buffer, format=image_format)
    image_bytes = buffer.getvalue()

    base64_str = base64.b64encode(image_bytes).decode("utf-8")
    return image_bytes, base64_str
