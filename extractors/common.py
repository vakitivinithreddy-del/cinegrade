"""
common.py - small helpers shared by all extractors.

load_image():  reads an image file and resizes it to ANALYSIS_WIDTH, so every
               extractor sees exactly the same pixels.
box_mask():    turns a person box [x1, y1, x2, y2] into a True/False pixel mask.
"""

import cv2
import numpy as np

import config


def load_image(image_path):
    """
    Read an image as a BGR numpy array (OpenCV's colour order), resized so its
    width is config.ANALYSIS_WIDTH. Raises ValueError if the file can't be read.
    """
    # np.fromfile + imdecode (instead of cv2.imread) also works with
    # Windows paths that contain spaces or non-English characters.
    data = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    height, width = image.shape[:2]
    if width != config.ANALYSIS_WIDTH:
        new_height = round(height * config.ANALYSIS_WIDTH / width)
        image = cv2.resize(image, (config.ANALYSIS_WIDTH, new_height),
                           interpolation=cv2.INTER_AREA)
    return image


def box_mask(image_shape, box):
    """Return a True/False mask that is True inside box = [x1, y1, x2, y2]."""
    mask = np.zeros(image_shape[:2], dtype=bool)
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    mask[y1:y2, x1:x2] = True
    return mask
