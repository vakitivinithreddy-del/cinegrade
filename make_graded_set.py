"""
make_graded_set.py - Phase 6: build a test set where the TRUE colour grade is known.

Problem: for real photos we don't know the "correct" colour grade.
Solution: make our own. Take 200 photos with a neutral look and apply 5
colour grades to each one with simple maths (like a colourist would):

  teal_orange   : tint shadows teal, highlights orange (split-toning) + contrast
  warm_vintage  : warm colour shift + faded (lifted) blacks + less saturation
  cool_blue     : blue colour shift + slightly less saturation + contrast
  bleach_bypass : keep only 25% of the colour + strong contrast (desaturated)
  neutral       : the original photo, unchanged

The grade we applied IS the ground truth. Because every source photo appears
in all 5 grades, the same content shows up with different looks: a good
"shot specification" search must find images by GRADE, not by content.

Output: data/graded/<grade>__<photo>.jpg  (1000 images)
        data/graded/ground_truth.csv     (filename, grade, expected label, source photo)

Run:  python make_graded_set.py
"""

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from extractors.common import load_image


# ---------------------------------------------------------------------------
# Small colour tools. All work on RGB images with values 0..1.
# ---------------------------------------------------------------------------
def luminance(rgb):
    """Perceived brightness of each pixel (0..1), shape (height, width, 1)."""
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])[..., None]


def set_saturation(rgb, factor):
    """factor 0 = black & white, 1 = unchanged, >1 = more colourful."""
    grey = luminance(rgb)
    return grey + (rgb - grey) * factor


def s_curve(rgb, amount):
    """
    Contrast S-curve: darks get darker, brights get brighter.
    Mixes the image with smoothstep(x) = x*x*(3-2x); amount 0 = no change.
    """
    return (1 - amount) * rgb + amount * rgb * rgb * (3 - 2 * rgb)


# ---------------------------------------------------------------------------
# The five grades
# ---------------------------------------------------------------------------
def grade_teal_orange(rgb):
    y = luminance(rgb)
    shadow_weight = (1 - y) ** 2          # 1 for black pixels, 0 for white
    highlight_weight = y ** 2             # 0 for black pixels, 1 for white
    rgb = rgb + config.SPLIT_TONE_STRENGTH * (
        shadow_weight * np.array(config.TEAL_SHADOW_TINT)
        + highlight_weight * np.array(config.ORANGE_HIGHLIGHT_TINT))
    rgb = s_curve(np.clip(rgb, 0, 1), 0.5)
    return set_saturation(rgb, 1.15)


def grade_warm_vintage(rgb):
    rgb = rgb * np.array(config.WARM_MULTIPLY)
    rgb = config.VINTAGE_BLACK_LIFT + (1 - config.VINTAGE_BLACK_LIFT) * np.clip(rgb, 0, 1)
    return set_saturation(rgb, 0.85)


def grade_cool_blue(rgb):
    rgb = rgb * np.array(config.COOL_MULTIPLY)
    rgb = set_saturation(np.clip(rgb, 0, 1), 0.9)
    return s_curve(np.clip(rgb, 0, 1), 0.2)


def grade_bleach_bypass(rgb):
    rgb = set_saturation(rgb, config.BLEACH_SATURATION)
    return s_curve(np.clip(rgb, 0, 1), config.BLEACH_CONTRAST)


def grade_neutral(rgb):
    return rgb


GRADES = {
    "teal_orange": grade_teal_orange,
    "warm_vintage": grade_warm_vintage,
    "cool_blue": grade_cool_blue,
    "bleach_bypass": grade_bleach_bypass,
    "neutral": grade_neutral,
}


def pick_sources():
    """
    200 photos that CineMatch's colour extractor called "neutral" (no strong
    grade yet), never including the 150 photos used to tune thresholds.
    """
    index = pd.read_csv(config.INDEX_CSV)
    tuning = set(pd.read_csv(config.TUNING_SET_CSV)["filename"])
    candidates = index[(index["color_grade"] == "neutral") & ~index["filename"].isin(tuning)]
    return candidates.sample(config.NUM_GRADED_SOURCES,
                             random_state=config.RANDOM_SEED)["filename"].tolist()


def main():
    config.GRADED_DIR.mkdir(parents=True, exist_ok=True)
    sources = pick_sources()
    rows = []
    for source in tqdm(sources, desc="grading"):
        bgr = load_image(config.IMAGES_DIR / source)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        for grade, apply_grade in GRADES.items():
            graded = np.clip(apply_grade(rgb), 0, 1)
            out_bgr = cv2.cvtColor((graded * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
            filename = f"{grade}__{source}"
            # imencode + tofile (instead of imwrite) also works with any Windows path
            cv2.imencode(".jpg", out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
                str(config.GRADED_DIR / filename))
            rows.append({"filename": filename, "grade": grade,
                         "expected_label": config.GRADE_TO_LABEL[grade], "source": source})

    pd.DataFrame(rows).to_csv(config.GRADED_GROUND_TRUTH_CSV, index=False)
    print(f"Saved {len(rows)} graded images ({len(sources)} photos x {len(GRADES)} grades) "
          f"to {config.GRADED_DIR}")


if __name__ == "__main__":
    main()
