"""
config.py - ONE place for every path, setting and threshold in CineMatch.

If you want to tune how the system behaves, change numbers here,
not inside the other files.

Phase 1 only fills in paths and dataset settings.
Attribute thresholds (brightness cutoffs, hue ranges, size ratios, ...)
are added in Phase 2.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (pathlib works the same on Windows, Mac and Linux)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"          # main image collection
GRADED_DIR = DATA_DIR / "graded"          # synthetic colour-graded images
LABELS_CSV = DATA_DIR / "labels.csv"      # my hand labels
RESULTS_DIR = PROJECT_DIR / "results"     # tables, plots, result grids

# The search index (built once by build_index.py)
INDEX_CSV = DATA_DIR / "index.csv"                     # one row per image: labels + scores
EMBEDDINGS_NPY = DATA_DIR / "clip_embeddings.npy"      # CLIP vectors, same row order

# Unsplash Lite download files
UNSPLASH_DIR = DATA_DIR / "unsplash_lite"                 # zip + extracted TSV
UNSPLASH_ZIP = UNSPLASH_DIR / "unsplash-lite.zip"
UNSPLASH_PHOTOS_TSV = UNSPLASH_DIR / "photos.tsv000"      # list of photo URLs
IMAGES_METADATA_CSV = DATA_DIR / "images_metadata.csv"    # id, photographer, url

# ---------------------------------------------------------------------------
# Dataset settings
# ---------------------------------------------------------------------------
# Direct link to the zip. (The friendly link https://unsplash.com/data/lite/latest
# redirects here, but unsplash.com returns "403 Forbidden" to Python scripts.)
UNSPLASH_LITE_URL = ("https://unsplash-datasets.s3.amazonaws.com/lite/latest/"
                     "unsplash-research-dataset-lite-latest.zip")

NUM_IMAGES = 1500        # how many photos to download
IMAGE_WIDTH = 640        # Unsplash resizes on their server to this width (px)
RANDOM_SEED = 42         # fixed seed -> the same 1500 photos every time
DOWNLOAD_WORKERS = 8     # how many photos to download at the same time

# Unsplash Lite is mostly landscapes/nature (only ~14% of photos show people).
# Shot scale, depth of field and composition need people to be meaningful,
# so we pick this fraction of photos whose AI caption mentions a person.
PEOPLE_FRACTION = 0.5
PEOPLE_CAPTION_WORDS = [
    "man", "men", "woman", "women", "person", "people", "girl", "boy",
    "child", "children", "kid", "kids", "couple", "lady", "guy", "portrait",
]

# ---------------------------------------------------------------------------
# Models (downloaded automatically the first time, kept in models/)
# ---------------------------------------------------------------------------
MODELS_DIR = PROJECT_DIR / "models"
YOLO_WEIGHTS = MODELS_DIR / "yolov8n.pt"      # small person detector, ~6 MB
CLIP_MODEL = "ViT-B-32"                       # small CLIP, runs fine on CPU
CLIP_PRETRAINED = "laion2b_s34b_b79k"         # which trained weights to use

# Every image is resized to this width before analysis, so numbers like
# sharpness are comparable between images of different sizes.
ANALYSIS_WIDTH = 640

# ===========================================================================
# ATTRIBUTE THRESHOLDS  (Phase 2)  - tune these!
# Scales used below:
#   L (lightness, from Lab colour space): 0 = black ... 100 = white
#   a*: negative = green, positive = magenta/red
#   b*: negative = blue,  positive = yellow/orange   ("warmth")
#   Hue (from HSV): degrees on the colour wheel, 0 = red, 30 = orange,
#                   60 = yellow, 120 = green, 180 = cyan, 240 = blue
#   Saturation (from HSV): 0 = grey ... 1 = fully vivid colour
# ===========================================================================

# --- 1. Colour grade (split-toning) ----------------------------------------
SHADOW_L_MAX = 35          # pixels darker than this are "shadows"
HIGHLIGHT_L_MIN = 65       # pixels brighter than this are "highlights"
MIN_VALUE_FOR_COLOR = 0.06 # ignore near-black pixels (their hue is just noise)
MIN_TONE_PIXELS = 0.02     # shadows/highlights must cover >= 2% of the image
                           # for their hue to count

TEAL_HUE_RANGE = (170, 230)    # cyan / teal / steel-blue (below 170 is green)
ORANGE_HUE_RANGE = (10, 55)    # orange / amber / skin tones
MIN_TONE_SATURATION = 0.12     # shadow/highlight colour must be at least this vivid

DESATURATED_MAX_P90_SAT = 0.22 # desaturated = even the most colourful 10% of pixels
                               # have saturation below this (90th percentile).
                               # (Using the AVERAGE saturation wrongly called a red
                               #  flower on a big white wall "desaturated".)
WARM_MIN_B = 10                # mean b* above this = warm ...
WARM_MIN_A = -5                # ... AND mean a* above this (b* alone also rises for
                               #     yellow-GREEN, e.g. leaves, which isn't "warm")
COOL_MAX_B = -4                # mean b* below this = cool_blue

COLOR_GRADE_LABELS = ["teal_orange", "warm", "cool_blue", "desaturated", "neutral"]

# --- 2. Lighting -------------------------------------------------------------
DARK_PIXEL_L = 25          # a pixel darker than this counts as "dark"
BRIGHT_PIXEL_L = 75        # a pixel brighter than this counts as "bright"
LOW_KEY_MAX_MEAN_L = 35    # low_key: mean brightness below this ...
LOW_KEY_MIN_DARK = 0.45    # ... AND at least 45% dark pixels
HIGH_KEY_MIN_MEAN_L = 65   # high_key: mean brightness above this ...
HIGH_KEY_MAX_DARK = 0.05   # ... AND at most 5% dark pixels
SILHOUETTE_MAX_SUBJECT_L = 25  # silhouette: person region darker than this ...
SILHOUETTE_MIN_DIFF_L = 30     # ... AND background brighter by at least this much

LIGHTING_LABELS = ["low_key", "high_key", "normal", "silhouette"]

# --- 3. Shot scale (YOLOv8n person box) --------------------------------------
PERSON_MIN_CONFIDENCE = 0.40   # ignore weaker person detections
CLOSE_UP_MIN_RATIO = 0.55      # largest person box >= 55% of frame = close_up
MEDIUM_MIN_RATIO = 0.10        # 10% - 55% = medium, below 10% = wide

SHOT_SCALE_LABELS = ["close_up", "medium", "wide", "no_person"]

# --- 4. Depth of field (Laplacian sharpness) ----------------------------------
CENTER_REGION_FRACTION = 0.5   # no person: subject = centre 50% x 50% of frame
MIN_PERSON_FRACTION_DOF = 0.03 # person box smaller than 3% of frame is too tiny to
                               # measure sharpness on -> use the centre region instead
MIN_BACKGROUND_FRACTION = 0.10 # if background is < 10% of frame (huge person box) ...
BORDER_FRACTION = 0.10         # ... use the outer 10% border as background
SHALLOW_MIN_RATIO = 3.0        # subject >= 3x sharper than background = shallow

DOF_LABELS = ["shallow", "deep"]

# --- 5. Composition -----------------------------------------------------------
SALIENCY_SIZE = 64             # saliency map is computed on a 64x64 thumbnail
SALIENCY_BORDER_PIXELS = 4     # zero this many pixels at the edge of the 64x64 map
                               # (the FFT makes the frame edges look falsely "salient")
SYMMETRY_MIN = 0.80            # mirror correlation >= this = symmetric
CENTERED_MAX_DIST = 0.12       # subject within this distance of the centre = centered
THIRDS_MAX_DIST = 0.12         # subject within this distance of a thirds point
                               # (distances are in fractions of the frame size)

COMPOSITION_LABELS = ["rule_of_thirds", "centered", "symmetric", "other"]

# --- 6. Mood + time of day (CLIP zero-shot) -----------------------------------
# Several prompts per class; CLIP compares the image with each class's prompts
# and the class whose prompts match best wins.
TIME_OF_DAY_PROMPTS = {
    "golden_hour": ["a photo taken at golden hour",
                    "a photo lit by warm, low sunlight at sunset or sunrise"],
    "night":       ["a photo taken at night",
                    "a night-time photo in the dark with artificial lights"],
    "daytime":     ["a photo taken during the day",
                    "a photo in ordinary daylight"],
}
MOOD_PROMPTS = {
    "moody":    ["a dark, moody photo", "a gloomy, atmospheric photo"],
    "cheerful": ["a bright, cheerful photo", "a happy, joyful photo"],
    "calm":     ["a calm, peaceful photo", "a serene, tranquil photo"],
    "dramatic": ["a dramatic, intense photo", "a photo with dramatic lighting"],
}

# All attributes and their possible labels (used by search.py and app.py)
ATTRIBUTE_LABELS = {
    "color_grade": COLOR_GRADE_LABELS,
    "lighting": LIGHTING_LABELS,
    "shot_scale": SHOT_SCALE_LABELS,
    "depth_of_field": DOF_LABELS,
    "composition": COMPOSITION_LABELS,
    "time_of_day": list(TIME_OF_DAY_PROMPTS),
    "mood": list(MOOD_PROMPTS),
}

# ===========================================================================
# SEARCH  (Phase 4)
# ===========================================================================
# Score of one attribute for one image (0..1):
#   LABEL_MATCH_SHARE x (1 if the label matches, else 0)
# + (1 - LABEL_MATCH_SHARE) x "strength" (how strongly the image shows the
#                                          wanted value, from its numbers)
# So a matching image scores 0.6 .. 1.0, a near-miss can still get up to 0.4.
LABEL_MATCH_SHARE = 0.6

HUE_FALLOFF = 40              # hue this many degrees outside the wanted range = 0 credit
TEAL_ORANGE_FULL_SPLIT = 20   # highlights this much warmer (b*) than shadows = full credit
MID_BRIGHTNESS_L = 50         # "middle" brightness, zero credit for low/high key
LOW_KEY_FULL_L = 15           # mean L at or below this = strongest low key
HIGH_KEY_FULL_L = 85          # mean L at or above this = strongest high key
CLOSE_UP_FULL_RATIO = 0.90    # person box this big = strongest close-up

DEFAULT_TOP_K = 12
MAX_TOP_K = 50                # the app lets you ask for 1 .. MAX_TOP_K results

# Keyword parser: phrase in the typed text -> (attribute, value).
# Longer phrases are checked first, so "golden hour" wins over "golden".
KEYWORDS = {
    # colour grade
    "teal and orange": ("color_grade", "teal_orange"), "orange and teal": ("color_grade", "teal_orange"),
    "teal orange": ("color_grade", "teal_orange"), "teal-orange": ("color_grade", "teal_orange"),
    "warm": ("color_grade", "warm"), "orange": ("color_grade", "warm"), "golden tones": ("color_grade", "warm"),
    "cool": ("color_grade", "cool_blue"), "cold": ("color_grade", "cool_blue"), "blue": ("color_grade", "cool_blue"),
    "desaturated": ("color_grade", "desaturated"), "muted": ("color_grade", "desaturated"),
    "black and white": ("color_grade", "desaturated"), "monochrome": ("color_grade", "desaturated"),
    "bleach bypass": ("color_grade", "desaturated"), "neutral": ("color_grade", "neutral"),
    # lighting
    "low key": ("lighting", "low_key"), "low-key": ("lighting", "low_key"), "dark": ("lighting", "low_key"),
    "noir": ("lighting", "low_key"), "high key": ("lighting", "high_key"), "high-key": ("lighting", "high_key"),
    "bright": ("lighting", "high_key"), "airy": ("lighting", "high_key"),
    "silhouette": ("lighting", "silhouette"), "silhouetted": ("lighting", "silhouette"),
    # shot scale
    "close-up": ("shot_scale", "close_up"), "close up": ("shot_scale", "close_up"), "closeup": ("shot_scale", "close_up"),
    "medium shot": ("shot_scale", "medium"), "waist up": ("shot_scale", "medium"),
    "wide shot": ("shot_scale", "wide"), "wide": ("shot_scale", "wide"), "establishing shot": ("shot_scale", "wide"),
    "no people": ("shot_scale", "no_person"), "no person": ("shot_scale", "no_person"), "empty": ("shot_scale", "no_person"),
    # depth of field
    "shallow depth of field": ("depth_of_field", "shallow"), "shallow": ("depth_of_field", "shallow"),
    "bokeh": ("depth_of_field", "shallow"), "blurry background": ("depth_of_field", "shallow"),
    "deep focus": ("depth_of_field", "deep"), "deep depth of field": ("depth_of_field", "deep"),
    "everything sharp": ("depth_of_field", "deep"),
    # composition
    "rule of thirds": ("composition", "rule_of_thirds"), "thirds": ("composition", "rule_of_thirds"),
    "off-centre": ("composition", "rule_of_thirds"), "off-center": ("composition", "rule_of_thirds"),
    "centered": ("composition", "centered"), "centred": ("composition", "centered"), "central": ("composition", "centered"),
    "symmetric": ("composition", "symmetric"), "symmetrical": ("composition", "symmetric"), "symmetry": ("composition", "symmetric"),
    # time of day
    "golden hour": ("time_of_day", "golden_hour"), "sunset": ("time_of_day", "golden_hour"),
    "sunrise": ("time_of_day", "golden_hour"), "night": ("time_of_day", "night"),
    "nighttime": ("time_of_day", "night"), "daytime": ("time_of_day", "daytime"), "daylight": ("time_of_day", "daytime"),
    # mood
    "moody": ("mood", "moody"), "gloomy": ("mood", "moody"), "cheerful": ("mood", "cheerful"),
    "happy": ("mood", "cheerful"), "joyful": ("mood", "cheerful"), "calm": ("mood", "calm"),
    "peaceful": ("mood", "calm"), "serene": ("mood", "calm"), "dramatic": ("mood", "dramatic"),
    "intense": ("mood", "dramatic"),
}
# Filler words dropped from the leftover text before it's sent to CLIP
STOPWORDS = {"a", "an", "the", "and", "with", "of", "in", "at", "on", "shot", "photo",
             "photos", "image", "images", "picture", "look", "lighting", "light", "style",
             "grade", "graded", "color", "colour", "tones", "mood", "vibe", "feel"}

# ===========================================================================
# EVALUATION  (Phase 6)
# ===========================================================================
# Images used to tune the thresholds above by eye (Phase 2). They are kept
# OUT of every test set, so the accuracy we report is on unseen images.
TUNING_SET_CSV = RESULTS_DIR / "phase2_extractor_test_150.csv"

# --- Synthetic colour-graded set (make_graded_set.py) ---
NUM_GRADED_SOURCES = 200            # neutral source photos, each graded 5 ways
GRADED_GROUND_TRUTH_CSV = GRADED_DIR / "ground_truth.csv"
GRADED_INDEX_CSV = DATA_DIR / "graded_index.csv"
GRADED_EMBEDDINGS_NPY = DATA_DIR / "graded_embeddings.npy"

# grade name -> the colour_grade label CineMatch should find for it
GRADE_TO_LABEL = {
    "teal_orange": "teal_orange",
    "warm_vintage": "warm",
    "cool_blue": "cool_blue",
    "bleach_bypass": "desaturated",
    "neutral": "neutral",
}
# Settings of the simple colour transforms (RGB values are 0..1)
TEAL_SHADOW_TINT = (-0.6, 0.15, 0.5)      # added to dark pixels  (less red, more blue/green)
ORANGE_HIGHLIGHT_TINT = (0.55, 0.15, -0.5)  # added to bright pixels (more red, less blue)
SPLIT_TONE_STRENGTH = 0.15
WARM_MULTIPLY = (1.08, 1.0, 0.85)         # R, G, B multipliers
COOL_MULTIPLY = (0.88, 0.98, 1.12)
VINTAGE_BLACK_LIFT = 0.06                 # faded blacks: black becomes 6% grey
BLEACH_SATURATION = 0.25                  # keep only 25% of the colour
BLEACH_CONTRAST = 0.6                     # strength of the S-curve (0 = none, 1 = strong)

# --- Hand labels (label_tool.py) ---
LABEL_TARGET = 200                        # how many images to hand-label
HAND_LABEL_ATTRIBUTES = ["lighting", "shot_scale", "depth_of_field", "composition"]

# --- evaluate.py ---
EVAL_K = 10                     # Precision@10
HIST_BINS = (16, 4, 4)          # colour-histogram baseline: hue x saturation x value bins

# CLIP-only baseline sentences for Experiment A (one per synthetic grade)
GRADE_TEXT_PROMPTS = {
    "teal_orange": "a teal and orange color graded photo",
    "warm_vintage": "a warm vintage color graded photo",
    "cool_blue": "a cool blue color graded photo",
    "bleach_bypass": "a desaturated bleach bypass photo",
    "neutral": "a photo with natural, neutral colors",
}

# Experiment B: label values that make sense in a user query
# ("normal" lighting and "other" composition are "none of the above", so not queried)
QUERY_VALUES = {
    "lighting": ["low_key", "high_key", "silhouette"],
    "shot_scale": ["close_up", "medium", "wide", "no_person"],
    "depth_of_field": ["shallow", "deep"],
    "composition": ["rule_of_thirds", "centered", "symmetric"],
}
EXPB_NUM_QUERIES = 20           # how many multi-attribute queries to test
EXPB_MIN_RELEVANT = 5           # a query needs at least this many correct answers
# Phrases used to turn a query into ONE sentence for the CLIP-only baseline
CLIP_QUERY_PHRASES = {
    "lighting": {"low_key": "dark low-key lighting",
                 "high_key": "bright high-key lighting",
                 "silhouette": "a dark silhouette against a bright background"},
    "shot_scale": {"close_up": "a close-up of a person's face",
                   "medium": "a medium shot of a person from the waist up",
                   "wide": "a wide shot with a small full-body person in the scene",
                   "no_person": "no people in it"},
    "depth_of_field": {"shallow": "shallow depth of field and a blurred background",
                       "deep": "deep focus with everything sharp"},
    "composition": {"rule_of_thirds": "the subject placed off-centre by the rule of thirds",
                    "centered": "the subject centred in the frame",
                    "symmetric": "a symmetrical composition"},
}

# Chart colours (one fixed colour per method, colour-blind-checked palette)
METHOD_COLORS = {
    "CineMatch": "#2a78d6",          # blue
    "Colour histogram": "#eb6834",   # orange
    "CLIP text only": "#1baf7a",     # aqua
    "Random order": "#9a9893",       # grey = reference line, not a real method
}
