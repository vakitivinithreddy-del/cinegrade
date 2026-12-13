"""
lighting.py - what is the lighting style?

Film language:  low_key    = mostly dark, deep shadows (noir, thriller)
                high_key   = bright, few shadows (comedy, adverts)
                silhouette = dark subject against a much brighter background
                normal     = everything else

Steps:
  1. Take L (lightness 0..100) from the Lab colour space.
  2. Compute histogram statistics:
        mean_brightness = average L
        pct_dark        = fraction of pixels with L < DARK_PIXEL_L
        pct_bright      = fraction of pixels with L > BRIGHT_PIXEL_L
        contrast        = standard deviation of L
  3. If we know where the person is (box from shot_scale.py), compare the
     brightness inside the box with the brightness outside it -> silhouette.
     If there is no person box, the silhouette check is skipped.
  4. Otherwise decide low_key / high_key / normal from the statistics.
"""

import cv2
import numpy as np

import config
from extractors.common import box_mask, load_image


def extract(image_path, person_box=None):
    image = load_image(image_path)
    L = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]

    mean_brightness = float(L.mean())
    pct_dark = float((L < config.DARK_PIXEL_L).mean())
    pct_bright = float((L > config.BRIGHT_PIXEL_L).mean())
    contrast = float(L.std())

    # Silhouette check (only possible when we know where the person is)
    subject_brightness = float("nan")
    background_brightness = float("nan")
    is_silhouette = False
    if person_box is not None:
        inside = box_mask(L.shape, person_box)
        if inside.any() and (~inside).any():
            subject_brightness = float(L[inside].mean())
            background_brightness = float(L[~inside].mean())
            is_silhouette = (
                subject_brightness < config.SILHOUETTE_MAX_SUBJECT_L
                and background_brightness - subject_brightness >= config.SILHOUETTE_MIN_DIFF_L
            )

    if is_silhouette:
        label = "silhouette"
    elif mean_brightness < config.LOW_KEY_MAX_MEAN_L and pct_dark >= config.LOW_KEY_MIN_DARK:
        label = "low_key"
    elif mean_brightness > config.HIGH_KEY_MIN_MEAN_L and pct_dark <= config.HIGH_KEY_MAX_DARK:
        label = "high_key"
    else:
        label = "normal"

    return {
        "lighting": label,
        "mean_brightness": mean_brightness,
        "pct_dark": pct_dark,
        "pct_bright": pct_bright,
        "contrast": contrast,
        "subject_brightness": subject_brightness,
        "background_brightness": background_brightness,
    }
