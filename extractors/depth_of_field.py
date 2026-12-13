"""
depth_of_field.py - is the background blurred (shallow) or sharp (deep)?

Film language:  shallow = subject sharp, background blurry ("bokeh", portraits)
                deep    = everything is about equally sharp (landscapes)

Steps:
  1. Apply the Laplacian filter to the greyscale image. It responds strongly
     to fine edges and detail; on blurry areas it is close to zero.
     The VARIANCE of the Laplacian in a region = how sharp that region is.
  2. Subject region   = person box (from shot_scale.py), or the centre
                        50% x 50% of the frame if there is no person
                        (or the person is tiny, < 3% of the frame).
     Background region = everything outside the subject region.
     (If the person box fills almost the whole frame, the outer border strip
      is used as background instead.)
  3. sharpness_ratio = subject sharpness / background sharpness.
     ratio >= SHALLOW_MIN_RATIO -> shallow, else deep.

Known limitation: a smooth area that is in focus (clear sky, plain wall) also
has low Laplacian variance, so it can look "blurry" to this method.
"""

import cv2
import numpy as np

import config
from extractors.common import box_mask, load_image


def extract(image_path, person_box=None):
    image = load_image(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    height, width = gray.shape

    # Subject region: the person box, or the centre of the frame
    # (a tiny far-away person has too few pixels to measure sharpness on)
    person = box_mask(gray.shape, person_box) if person_box is not None else None
    if person is not None and person.mean() >= config.MIN_PERSON_FRACTION_DOF:
        subject = person
        region = "person"
    else:
        f = config.CENTER_REGION_FRACTION
        x1, y1 = width * (1 - f) / 2, height * (1 - f) / 2
        subject = box_mask(gray.shape, [x1, y1, width - x1, height - y1])
        region = "centre"

    # Background region: everything else (or the outer border if too small)
    background = ~subject
    if background.mean() < config.MIN_BACKGROUND_FRACTION:
        bx, by = int(width * config.BORDER_FRACTION), int(height * config.BORDER_FRACTION)
        background = np.ones_like(subject)
        background[by:height - by, bx:width - bx] = False

    subject_sharpness = float(laplacian[subject].var())
    background_sharpness = float(laplacian[background].var())
    sharpness_ratio = subject_sharpness / (background_sharpness + 1e-6)

    label = "shallow" if sharpness_ratio >= config.SHALLOW_MIN_RATIO else "deep"

    return {
        "depth_of_field": label,
        "subject_sharpness": subject_sharpness,
        "background_sharpness": background_sharpness,
        "sharpness_ratio": sharpness_ratio,
        "dof_region": region,
    }
