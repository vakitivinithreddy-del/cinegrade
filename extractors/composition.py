"""
composition.py - where is the subject placed in the frame?

Film language:  rule_of_thirds = subject near one of the 4 points where the
                                 lines dividing the frame in thirds cross
                centered       = subject in the middle of the frame
                symmetric      = left half is a mirror image of the right half
                other          = none of these

Steps:
  1. Find the subject centre:
       - centre of the person box (from shot_scale.py), if there is a person
       - otherwise the peak of a SALIENCY map ("what stands out"), computed
         with the Spectral Residual method (Hou & Zhang, 2007) in plain numpy
         (OpenCV's built-in saliency needs the extra opencv-contrib package).
  2. Coordinates are fractions of the frame (0..1), so the thirds points are
     (1/3,1/3) (2/3,1/3) (1/3,2/3) (2/3,2/3) and the centre is (0.5, 0.5).
     Measure the distance from the subject to the nearest thirds point
     and to the centre.
  3. Symmetry = correlation between the image and its left-right mirror
     (1.0 = perfect mirror, 0 = unrelated).
  4. Label: symmetric if symmetry is high, else centered / rule_of_thirds if
     the subject is close enough to the centre / a thirds point, else other.
"""

import math

import cv2
import numpy as np

import config
from extractors.common import load_image

THIRDS_POINTS = [(1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3)]


def saliency_peak(gray):
    """
    Spectral Residual saliency. Returns (x, y) of the most salient spot as
    fractions of the frame (0..1).

    In short: the "average" part of an image's frequency spectrum describes
    ordinary background texture; whatever is left over (the residual) points
    to the parts that stand out.
    """
    n = config.SALIENCY_SIZE
    small = cv2.resize(gray, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)

    spectrum = np.fft.fft2(small)
    log_amplitude = np.log(np.abs(spectrum) + 1e-8)
    phase = np.angle(spectrum)
    residual = log_amplitude - cv2.blur(log_amplitude, (3, 3))

    saliency = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2

    # The FFT treats the image as if it repeats like a tile, so the frame
    # edges look like strong "jumps" and become falsely salient. Remove a thin
    # border BEFORE smoothing, otherwise the smoothing spreads it inwards.
    b = config.SALIENCY_BORDER_PIXELS
    saliency[:b, :] = saliency[-b:, :] = 0
    saliency[:, :b] = saliency[:, -b:] = 0
    saliency = cv2.GaussianBlur(saliency, (0, 0), sigmaX=n / 16)  # smooth the map

    y, x = np.unravel_index(saliency.argmax(), saliency.shape)
    return (x + 0.5) / n, (y + 0.5) / n


def mirror_symmetry(gray):
    """
    Correlation between the image and its left-right mirror image.
    We first subtract each row's average brightness: a plain top-to-bottom
    change (bright sky above, dark ground below) mirrors perfectly and would
    make almost every landscape look "symmetric".
    """
    n = config.SALIENCY_SIZE
    small = cv2.resize(gray, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=1.0)
    small = small - small.mean(axis=1, keepdims=True)
    mirrored = np.fliplr(small)

    denominator = np.sqrt((small ** 2).sum() * (mirrored ** 2).sum())
    if denominator == 0:
        return 0.0  # completely flat image
    return float((small * mirrored).sum() / denominator)


def extract(image_path, person_box=None):
    image = load_image(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    if person_box is not None:
        x1, y1, x2, y2 = person_box
        subject_x, subject_y = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
        source = "person"
    else:
        subject_x, subject_y = saliency_peak(gray)
        source = "saliency"

    dist_to_center = math.hypot(subject_x - 0.5, subject_y - 0.5)
    dist_to_thirds = min(math.hypot(subject_x - px, subject_y - py) for px, py in THIRDS_POINTS)
    symmetry = mirror_symmetry(gray)

    if symmetry >= config.SYMMETRY_MIN:
        label = "symmetric"
    elif dist_to_center <= config.CENTERED_MAX_DIST:
        label = "centered"
    elif dist_to_thirds <= config.THIRDS_MAX_DIST:
        label = "rule_of_thirds"
    else:
        label = "other"

    return {
        "composition": label,
        "subject_x": float(subject_x),
        "subject_y": float(subject_y),
        "subject_source": source,
        "dist_to_thirds": dist_to_thirds,
        "dist_to_center": dist_to_center,
        "symmetry": symmetry,
    }
