"""
color_grade.py - what colour "look" (grade) does the image have?

Idea (split-toning analysis):
  Colourists often tint the DARK parts (shadows) and the BRIGHT parts
  (highlights) differently. The famous "teal & orange" Hollywood look has
  teal/blue shadows and warm orange highlights (skin tones).

Steps:
  1. Convert the image to Lab (L = lightness, b* = blue<->yellow warmth)
     and to HSV (H = hue angle on the colour wheel, S = saturation).
  2. Split pixels by lightness: shadows (L < 35), highlights (L > 65).
  3. Measure the average hue + saturation of the shadows and of the highlights,
     plus the overall warmth (mean a*, b*) and saturation (mean and the
     90th percentile = how vivid the most colourful 10% of pixels are).
  4. Decide the label with simple rules (thresholds are in config.py):
       desaturated  -> even the most colourful 10% of pixels are dull
       teal_orange  -> shadows are teal/cyan AND highlights are orange
       warm         -> overall b* is clearly yellow/orange (and a* not green)
       cool_blue    -> overall b* is clearly blue
       neutral      -> none of the above
"""

import math

import cv2
import numpy as np

import config
from extractors.common import load_image


def mean_hue_and_saturation(hue, sat, mask):
    """
    Average hue (degrees) and saturation of the pixels where mask is True.

    Hue is an ANGLE (359 deg and 1 deg are both red), so we can't just average
    the numbers. Instead each pixel is an arrow pointing at its hue, and
    vivid pixels get longer arrows (weighted by saturation). The direction
    of the sum of all arrows is the average hue.
    Returns (nan, 0.0) if the region is too small to trust.
    """
    if mask.mean() < config.MIN_TONE_PIXELS:
        return float("nan"), 0.0

    h = np.radians(hue[mask])
    s = sat[mask]
    mean_sat = float(s.mean())
    if s.sum() == 0:
        return float("nan"), mean_sat
    mean_hue = math.degrees(math.atan2((s * np.sin(h)).sum(), (s * np.cos(h)).sum())) % 360
    return mean_hue, mean_sat


def hue_in_range(hue, hue_range):
    """True if hue (degrees) lies inside hue_range = (low, high)."""
    low, high = hue_range
    if math.isnan(hue):
        return False
    if low <= high:
        return low <= hue <= high
    return hue >= low or hue <= high  # range that wraps past 360, e.g. (340, 20)


def extract(image_path):
    image = load_image(image_path)
    image01 = image.astype(np.float32) / 255.0      # float image -> nice units

    lab = cv2.cvtColor(image01, cv2.COLOR_BGR2Lab)  # L 0..100, a/b about -128..127
    hsv = cv2.cvtColor(image01, cv2.COLOR_BGR2HSV)  # H 0..360, S 0..1, V 0..1
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    hue, sat, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    usable = value > config.MIN_VALUE_FOR_COLOR     # skip near-black pixels
    shadows = (L < config.SHADOW_L_MAX) & usable
    highlights = (L > config.HIGHLIGHT_L_MIN) & usable

    shadow_hue, shadow_sat = mean_hue_and_saturation(hue, sat, shadows)
    highlight_hue, highlight_sat = mean_hue_and_saturation(hue, sat, highlights)

    mean_sat = float(sat[usable].mean()) if usable.any() else 0.0
    # saturation of the most colourful 10% of pixels (90th percentile)
    sat_p90 = float(np.percentile(sat[usable], 90)) if usable.any() else 0.0
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    # warmth (b*) of shadows and highlights; "split_tone" = how much warmer the
    # highlights are than the shadows (big and positive for teal & orange)
    shadow_b = float(b[shadows].mean()) if shadows.any() else 0.0
    highlight_b = float(b[highlights].mean()) if highlights.any() else 0.0
    split_tone = highlight_b - shadow_b

    # --- decide the label (order matters: first rule that fits wins) ---
    shadows_teal = (hue_in_range(shadow_hue, config.TEAL_HUE_RANGE)
                    and shadow_sat >= config.MIN_TONE_SATURATION)
    highlights_orange = (hue_in_range(highlight_hue, config.ORANGE_HUE_RANGE)
                         and highlight_sat >= config.MIN_TONE_SATURATION)

    if sat_p90 < config.DESATURATED_MAX_P90_SAT:
        label = "desaturated"
    elif shadows_teal and highlights_orange:
        label = "teal_orange"
    elif mean_b > config.WARM_MIN_B and mean_a > config.WARM_MIN_A:
        label = "warm"
    elif mean_b < config.COOL_MAX_B:
        label = "cool_blue"
    else:
        label = "neutral"

    return {
        "color_grade": label,
        "shadow_hue": shadow_hue,
        "shadow_sat": shadow_sat,
        "highlight_hue": highlight_hue,
        "highlight_sat": highlight_sat,
        "shadow_b": shadow_b,
        "highlight_b": highlight_b,
        "split_tone": split_tone,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_sat": mean_sat,
        "sat_p90": sat_p90,
    }
