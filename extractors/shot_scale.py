"""
shot_scale.py - how big is the person in the frame?

Film language:  close_up  = face/head fills the frame
                medium    = waist-up
                wide      = whole body small in a big scene
                no_person = no person found

Steps:
  1. Run YOLOv8n (a small pre-trained object detector) and keep only
     "person" boxes with confidence >= PERSON_MIN_CONFIDENCE.
  2. Take the LARGEST person box and compute
        area_ratio = box area / whole image area      (0 .. 1)
  3. Big ratio -> close_up, middle -> medium, small -> wide (cut-offs in config.py).

The person box is also returned, because lighting.py, depth_of_field.py and
composition.py use it to know where the subject is.
"""

from ultralytics import YOLO

import config
from extractors.common import load_image

PERSON_CLASS_ID = 0   # in YOLO's COCO class list, 0 = "person"
_model = None         # loaded once, the first time it's needed


def get_model():
    global _model
    if _model is None:
        _model = YOLO(str(config.YOLO_WEIGHTS))
    return _model


def extract(image_path):
    image = load_image(image_path)
    height, width = image.shape[:2]

    result = get_model()(image, classes=[PERSON_CLASS_ID],
                         conf=config.PERSON_MIN_CONFIDENCE, verbose=False)[0]
    boxes = result.boxes.xyxy.cpu().numpy()        # one row per person: x1 y1 x2 y2
    confidences = result.boxes.conf.cpu().numpy()

    if len(boxes) == 0:
        return {"shot_scale": "no_person", "person_count": 0,
                "person_area_ratio": 0.0, "person_confidence": 0.0,
                "person_box": None}

    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    biggest = int(areas.argmax())
    area_ratio = float(areas[biggest] / (width * height))

    if area_ratio >= config.CLOSE_UP_MIN_RATIO:
        label = "close_up"
    elif area_ratio >= config.MEDIUM_MIN_RATIO:
        label = "medium"
    else:
        label = "wide"

    return {
        "shot_scale": label,
        "person_count": len(boxes),
        "person_area_ratio": area_ratio,
        "person_confidence": float(confidences[biggest]),
        "person_box": [round(float(v), 1) for v in boxes[biggest]],  # [x1, y1, x2, y2]
    }
